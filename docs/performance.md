# Performance notebook

The main question is how long a coding agent waits for the next usable answer. A raw matrix rate, a fixed-history replay and a generated tool call measure different things.

For AM4 and a dedicated RX 7900 XTX, start with [the AM4 profile](#am4-profile). See the [current thermal defaults](#http-replay-with-the-new-thermal-defaults), [earlier v0.1.0 replays](#v010-source-preview) at 79 °C and 84 °C, and [engine comparison](#engine-comparison-on-am4) with matching HTTP requests. Earlier entries preserve their original revisions and settings.

## HTTP replay with the new thermal defaults

Moeon `d3e2cc0` repeated the [v0.1.0 requests](#v010-source-preview) on the same Ryzen 7 5700X and RX 7900 XTX at 283 W. The [AM4 launcher](#am4-profile) used the default Moeon profile and a fresh server for each row. With the fans running, the [hotspot thresholds](setup.md#thermal-management) were 90 °C for small batches and 86 °C for large prefills. The CPU target stayed at 85 °C. The independent test supervisor kept its 89 °C GPU and 88 °C CPU stops.

The 4K and 16K columns show median **prefill / decode tok/s** including cooling, with 4,096 or 16,360 uncached input tokens and 128 generated tokens. Start and peak are the server’s junction readings before the first request and through the replay. The draft rows used the Q8_0 head and a local expert histogram.

| Settings | Rounds | Start | Peak | 4K prefill / decode | 16K prefill / decode |
|---|---:|---:|---:|---:|---:|
| Text only | 1–3 | 35 °C | 74 °C | 5,347 / 123.2 | 5,196 / 131.0 |
| Draft and profile | 1–3 | 45 °C | 80 °C | 5,201 / 168.2 | 5,130 / 173.2 |
| Draft and profile | 4–6 | 49 °C | 86 °C | 5,199 / 167.6 | 5,087 / 171.3 |

The [three replays](results/am4-v010-thermal.json) matched both request and response hashes for all 24 uncached prompts from `07cb3e8`. Four follow-ups with drafting also matched. Repeating the 16K prompt reused all 16,360 positions and took 20 ms to the first reasoning token. The 128-token generations used the entire budget on reasoning.

Across all 12 requests in the six-round run, cooling took 204 ms, including 152 ms on the first 4K request. The server recorded no decode cooling. The [earlier six-round run](results/am4-v010-http.json) at 84 °C started at 54 °C and recorded 6.40 s of cooling. The new run started 5 °C cooler. Starting temperature and fan behavior also affect these numbers, so the difference cannot be attributed to the target change alone.

## v0.1.0 source preview

Moeon `07cb3e8` ran on a Ryzen 7 5700X, 96 GiB DDR4-3200 and one RX 7900 XTX at 283 W. All replays in the table used the two Uncensored MXFP4_MOE shards, 65,536 positions, 16,384 rows per batch and a 512 MiB prefix cache. Moeon uses [scaled Q8](precision.md#scaled-q8-in-the-default-profile) by default. Rows marked “Previous default” predate this change. The [raw HTTP results](results/am4-v010-http.json) include request and response hashes, per-request timings, cooling and guard readings.

Throughput is in tokens per second. Start °C is the junction temperature before the first request. Each test started a fresh server. Each prompt had zero cached tokens. An uncached prompt can run on a warm card. **Wall** includes cooling and **active** subtracts measured cooling. Decode excludes the first generated token. These 128-token generations used their budget on reasoning. The first token in this test gives no assurance of a visible answer. For real client latency, see the [tool call and cached edit](agents.md#client-and-workflow-checks).

| Settings | Rounds | Start °C | Tokens | Prefill wall / active | Decode wall / active | Prefill cooling | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text only | 1–3 | 45 | 4,096 | 4,026 / 5,289 | 122.8 / 122.8 | 223 ms | 1.03 s |
| Text only | 1–3 | 45 | 16,360 | 3,962 / 5,077 | 128.4 / 130.7 | 907 ms | 4.14 s |
| Text + draft | 1–3 | 48 | 4,096 | 3,736 / 5,102 | 144.0 / 163.7 | 275 ms | 1.12 s |
| Text + draft | 1–3 | 48 | 16,360 | 3,699 / 4,866 | 140.4 / 164.6 | 1,060 ms | 4.46 s |
| Previous default | 1–3 | 55 | 4,096 | 4,288 / 5,261 | 164.3 / 164.3 | 180 ms | 0.97 s |
| Previous default | 1–3 | 55 | 16,360 | 4,136 / 5,177 | 167.8 / 167.8 | 790 ms | 3.99 s |
| v0.1.0 | 1–3 | 55 | 4,096 | 4,087 / 5,169 | 167.5 / 167.5 | 200 ms | 1.02 s |
| v0.1.0 | 1–3 | 55 | 16,360 | 4,030 / 5,081 | 170.7 / 170.7 | 840 ms | 4.09 s |
| Previous default | 4–6 | 56 | 4,096 | 4,056 / 5,254 | 166.2 / 166.2 | 230 ms | 1.03 s |
| Previous default | 4–6 | 56 | 16,360 | 4,026 / 5,128 | 177.0 / 177.0 | 872 ms | 4.08 s |
| v0.1.0 | 4–6 | 54 | 4,096 | 4,074 / 5,178 | 167.0 / 167.0 | 214 ms | 1.02 s |
| v0.1.0 | 4–6 | 54 | 16,360 | 3,952 / 5,044 | 170.3 / 170.3 | 891 ms | 4.16 s |
| Rebuilt Moeon | 1–3 | 50 | 4,096 | 4,914 / 5,185 | 167.8 / 167.8 | 45 ms | 0.85 s |
| Rebuilt Moeon | 1–3 | 50 | 16,360 | 4,655 / 5,159 | 170.9 / 170.9 | 343 ms | 3.55 s |
| Rebuilt Moeon (increased precision) | 1–3 | 53 | 4,096 | 2,810 / 3,608 | 164.8 / 164.8 | 305 ms | 1.48 s |
| Rebuilt Moeon (increased precision) | 1–3 | 53 | 16,360 | 2,750 / 3,515 | 168.5 / 168.5 | 1,295 ms | 5.98 s |

The first four rows used the former 79 °C target and a 76 °C large-prefill threshold without a local expert profile. The remaining rows used the Q8_0 draft head, a [local expert histogram](#build-a-local-expert-profile) and an 84 °C target with an 81 °C large-prefill threshold. A different expert placement can change both timing and outputs. All these runs predate the [90 °C and 86 °C defaults](setup.md#thermal-management).

The previous build (`7c9140d`) and v0.1.0 ran matching requests with the default profile. The previous build ran first in the three-round comparison. The order reversed for the two six-round runs. Scaled Q8 reduced median active prefill throughput by **1.45–1.87%** across the four comparisons. It [passed the independent accuracy checks](precision.md#scaled-q8-in-the-default-profile). The original default profile had missed the four-text decode KL limit. The corrected build reproduced the validated Q8 scores exactly. Compared with the previous build, 17 of 18 generated reasoning streams changed. The single-token kernels are unchanged, but changed prompt states affect the generated tokens and draft acceptance.

A [fresh build from a source archive](results/am4-v010-release.json) repeated the same three rounds. With the default profile, the request and response hashes matched the original candidate on all six uncached prompts and four follow-ups. The GPU started 5 °C cooler and paused less. On that binary, active prefill throughput was about 30–32% lower with Moeon (increased precision) (`--prefill accurate`) than with the default profile. Both profiles passed the two-client coding workflow.

Tuned v0.1.0 with the default profile exceeded 5,000 active prefill tok/s and 160 wall decode tok/s at both lengths. Sustained wall prefill remained below 5,000 tok/s at **both** lengths on this warmed card. The [cooler runs at `4287a64`](handoff.md#before-scaled-q8-at-4287a64) used earlier arithmetic. The power limit, pacing and external guards stayed in place. Further sustained prefill work is planned for v0.1.1.

In the [coding checks](results/am4-v010-agents.json), both six-turn sessions returned the expected calls and answers. At a 79 °C target they took 2.05 s together without drafting and 2.10 s with the draft head. The tuned configuration took 1.82 s. On a separate eight-client burst, median combined throughput was 235.0 tok/s with the draft head at 79 °C and 269.6 tok/s in the tuned configuration. These rates include prompt processing and cooling. The clients generated 920 tokens altogether in each burst.

The [mixed drafting check](../tools/draft_batch.py) on a fresh tuned server matched 28 of 28 replies and finish reasons across 2, 4 and 8 clients. The model also reproduced six exact file edits. In a separate overlap check, a short interactive reply started in 210 ms during a 32,768-token prompt. All of these checks used synthetic data. See [client setup and verification](agents.md#client-and-workflow-checks).

A [million-token synthetic retrieval](#full-window-retrieval-and-edits) took 9 min 29 s to first visible text. After a small edit the server reused 1,048,064 positions. The first visible text arrived in 615 ms. This required a live server and enough prefix cache to retain the log.

To reproduce the request mix, launch the [AM4 server](setup.md#start-the-server) on an idle GPU. Use a fresh process for each command. For the six-round run, take the median of rounds 4–6 per length from `measurements`. The top-level `medians` cover all rounds.

```sh
python3 tools/replay.py --cases 4k 16k --tokens 128 --rounds 3 --run 31014323 --clients 2 --pause 1 --require-cold
python3 tools/replay.py --cases 4k 16k --tokens 128 --rounds 6 --run 31014326 --clients 2 --pause 1 --require-cold
```

## Engine comparison on AM4

Moeon v0.1.0 at `07cb3e8` and [llama.cpp b13762 on Vulkan](#llamacpp-on-vulkan) replayed the requests from the [eight-slot Pyroclast 0.6.3 run](#pyroclast-063-on-am4) at `4342abb`. The [measurements](results/am4-v010-engines.json) include all three timed rounds, the 12 functional checks, the settings and hashes of the reconstructed request bodies. Both versions of the benchmark client constructed identical requests. Recalculating the Pyroclast medians from the archived logs reproduced the published numbers. These are separate runs on the same host.

The test host had a 5700X, 96 GiB DDR4-3200 and a 24 GiB RX 7900 XTX capped at 283 W. Moeon and Pyroclast used the same two [MXFP4_MOE shards](nemochonk.sha256), Q8_0 draft head and local expert histogram. Both servers allowed 65,536 positions, 16,384 input tokens per batch and eight conversations. Moeon used the AM4 launcher with 4,872 resident expert slots and a 512 MiB prefix cache. Pyroclast loaded 4,891 slots.

The [README comparison](../README.md#speed-on-am4) takes the highest observed rate for each metric independently over three rounds. The best prefill and decode rates can come from different rounds. Each row uses one fresh server, with the first Moeon run used for the default profile. The warmer repeat appears only in the detailed results below. A cold prompt cache means zero input tokens were reused. Timing excludes model loading and warmup.

Moeon [manages temperature automatically](setup.md#thermal-management). External benchmark wrappers paused Pyroclast and llama.cpp while queued GPU work could continue. All rates include cooling.

### What the client measured

Each configuration started with a fresh server on loopback. The [benchmark clients at `a1c0bbe`](https://github.com/tuukka-miettinen/Pyroclast/tree/a1c0bbef2b1121d3a86ad467b807b3ed2e621c66/tools) used marker `34b2ea43` for code and concurrent requests and nonce `a68c1225` for chat. All three engines ran the same sequence.

1. Warm up on code, then time three requests for one token after 1,058 fresh input tokens (1,068 on llama.cpp). Discard the readiness check.
2. Repeat a 44-token question, a 4,096-token prompt and a 16,360-token prompt in that order three times. The latter prompts have 289 and 1,165 synthetic records. Use greedy generation, low reasoning effort and a 512-token cap. Every timed prompt had zero cached tokens.
3. Check four instructions, four retrieval tasks and four tool calls requesting no reasoning. Both Moeon profiles and Pyroclast passed all 12. The llama.cpp template handled this request differently, as described below.
4. Send three bursts of eight simultaneous requests. Each burst generated 1,024 tokens. Divide that total by elapsed time from the first request to the last finish, including prefill.

Wait four seconds between cases or bursts. Each value below is a median of three observations. First token measures the first streamed fragment, including reasoning. First text measures time to the first visible answer fragment, including the wait for any preceding reasoning. A dash means the engine did not provide a separate answer stream. Generation rates exclude the first token. The engines produced different replies and accepted different numbers of draft tokens.

| Engine | Code prefill, tok/s | Short decode, tok/s | 4K first token / text (s) | 16K first token / text (s) | 8 clients, tok/s |
|---|---:|---:|---:|---:|---:|
| Moeon | 1,957 | 155.1 | 0.82 / 2.47 | 3.20 / 5.26 | 299.3 |
| Moeon, warmer repeat | 1,966 | 151.6 | 1.04 / 2.68 | 4.08 / 6.14 | 296.8 |
| Moeon (increased precision) | 1,832 | 154.6 | 1.20 / 2.83 | 5.80 / 8.38 | 290.9 |
| Pyroclast 0.6.3 | 2,158 | 148.4 | 1.01 / 2.76 | 3.66 / 6.67 | 169.9 |
| llama.cpp Vulkan | 643 | 45.8 | 4.23 / — | 16.80 / — | 54.6 |

The two runs of the default Moeon profile started at different junction temperatures before model loading. The nine single-stream replies and 24 concurrent replies matched between runs, including their finish reasons. Median cooling during the 16K prompt rose from under 5 ms to 847 ms. Prefill fell from 5,154 to 4,033 tok/s while decode shifted from 155.8 to 155.2 tok/s. Pyroclast had one run at these settings. Treat these differences as observations on this machine. For the text-only defaults and the shorter 128-token replay, see [the source preview measurements](#v010-source-preview). For a comparison with fixed token histories, see [numerical accuracy](precision.md#engine-comparison-on-am4).

### llama.cpp on Vulkan

The [run settings and measurements](results/am4-v010-engines.json) include the complete server arguments and the executable and library hashes for `llama-server` b13762. The Vulkan run used the same model, Q8_0 draft head, 65,536-token context and eight slots. The server used Flash Attention, a unified KV cache and `draft-mtp` with eight threads for both prefill and decode. Prompt reuse was disabled. Across the three 4K requests the server accepted 707 of 1,701 draft tokens. At 16K it accepted 824 of 1,933.

The cache size selected by `--moe-cache-fit` exceeded the Vulkan buffer limit. The benchmark used `--moe-cache-mib 8064 --n-cpu-moe 36 --load-mode none`, leaving the last two routed layers on the GPU. Three preliminary trials assigned 0%, 62% and 100% of cache misses to the CPU. The 0% trial gave the highest rate on both a code prefill and a short decode capped at 160 tokens. All three full rounds used that setting. The preliminary trials do not count toward the medians.

The external wrapper for llama.cpp started cooling earlier than Moeon or the wrapper for Pyroclast. Median paused time over the full request was 0.19 s at 4K and 1.47 s at 16K. Some GPU work can continue during those pauses. Only Moeon and Pyroclast used the local expert placement profile. These are results for specific configurations on one machine.

The 4K and 16K token counts matched. On the code request the GGUF chat template produced 1,068 input tokens and the single generated token yielded no visible text. On longer requests it returned reasoning in the content field, so the first answer time is unavailable. The table shows the first streamed content event for this build.

The GGUF template maps `reasoning_effort: none` to low reasoning and has no field for tool definitions. With this template, 0 of the 12 raw API checks passed. The first eight replies missed the exact text or JSON format and the last four produced no structured tool call. A different template or response parser could change this result. Use the [fixed-history comparison](precision.md#engine-comparison-on-am4) for numerical accuracy.

## AM4 profile

After the [standard setup](#standard-mode-on-the-radeon-rx-7900-xtx), run the [AM4 launcher](../examples/am4-xtx.sh) from the repository root. It targets a 24 GiB card, AVX2, FMA, F16C and the Linux k10temp sensor. It uses your existing model, draft and expert profile. The launcher sets [CPU pacing](#cpu-pacing-with-the-standard-gpu-settings) to 85 °C unless you specify another target. The engine defaults to [90 °C for the GPU hotspot and 86 °C during large prefills](setup.md#thermal-management) with the fans running. Hardware controls stay unchanged.

```sh
sh examples/am4-xtx.sh --port 8080
```

The launcher sets a 16,384-token batch limit, an average of 174 permanent experts per routed layer and `MOEON_CPU_WORKERS=am4`. Other settings come from the [AVX2 launcher](#one-launch-for-the-rx-7900-xtx-and-a-ryzen-with-avx2). With the Q8_0 draft loaded, the test machine had about 0.25 GiB of VRAM left before serving. If other applications use the card, reduce `MOEON_HOT`. For example, `MOEON_HOT=160 sh examples/am4-xtx.sh` leaves about 1.2 GiB more for other allocations.

The [AM4 worker setting](../crates/moeon-core/src/engine/host/am4.rs) counts distinct physical cores in the process affinity mask and respects the parallelism available to the process. It leaves placement to Linux. Without topology information it budgets two logical CPUs per core, rounding up. At most six workers handle small jobs. Large batches of sparse experts can use up to eight, with at least three groups per worker. Consecutive rows for one expert form groups of up to four. The caller counts as one worker, so a 5700X starts seven helpers and normally wakes five. Numeric settings keep a fixed pool of 1–16 workers. Zero turns CPU offload off.

The AM4 launcher also enables [faster cache adaptation for six to eight clients](#expert-placement-with-six-to-eight-clients) and [CPU experts above 4K](#cpu-experts-above-4k). It sets `MOEON_LONG_PREFILL_CPU_ROWS` to the value of `MOEON_PREFILL_CPU_ROWS` (384 by default) unless you specify a separate limit. The setting applies to the number of tokens in a single packed forward pass. Individual conversations can be shorter. The binary and the AVX2 launcher default to zero for both `MOEON_BUSY_CACHE` and the long-prompt limit.

### Image prompts and draft verification

The [v0.1.0 image and KV checks](results/am4-v010-release.json) used a Q8_0 draft head and an 82 °C junction target. The image server identified both colors after a 32,768-token log and restored all 32,852 positions on each repeat. In the overlap test, the client submitted a large image after it saw the first text at 122 ms. The server ran 48 interleaved steps and the largest gap between text events was 173 ms. The two-image reply matched at draft depths zero and three, with 54 of 121 proposed tokens accepted.

In a separate [resident versus RAM-backed comparison](../examples/spill.rs), all 3,932,160 FP32 scores and three proposals matched. Another test [interrupted a 16,384-token append](../examples/interrupt.rs) after a 196,608-token history to run a short stream. All 63,438,848 scores and three proposals matched their uninterrupted references across 239 interruptions.

#### Earlier AM4 measurements

The [AM4 image checks](results/am4-vision-spill.json) use the BF16 projector, the default prefill profile, a 65,536-position context, Q8_0 MTP and a one-block live KV window with a 1 GiB spill budget. Each image timing is one server-side observation. Queue time is separate. The first 224 × 224 image took 350 ms to the first token. A different image of the same size took 285 ms. Repeating the original prompt reused all 89 positions and took 0.17 ms. A 1,700 × 1,700 input, scaled to the maximum grid, took 5.17 s including text prefill. The encoder streams weights into two temporary buffers and can keep the worker busy during a large image.

The [vision test](../tools/vision.py) compared a two-image coding reply at MTP depths zero and three. The replies matched, with 54 out of 121 proposed tokens accepted. In another request, two pictures separated by job logs appeared in the correct order in the answer after 32,839 prompt positions. The server had moved 315 MiB of KV into RAM and staged 400 MiB back for wide prefills. A cached replay with drafting produced the same 35 tokens. A separate [resident versus streamed check](../examples/spill.rs) matched 2,097,152 FP32 scores and three proposals, including a rejected suffix across a page boundary.

On four **cached** coding prompts with source lookup disabled, [draft.py](../tools/draft.py) checked depths zero through four and automatic depth. All six responses per prompt had the same content and finish reason. Automatic depth accepted 292 out of 405 proposals. Pooled throughput after the first token was 190.0 tok/s with automatic depth and 113.1 tok/s at depth zero. These short histories exercise different workloads from the fresh 4K and 16K HTTP replays.

With source lookup enabled, [eight more cached prompts](results/am4-draft-check.json) tested two experimental draft policies against the default. The order rotated over three rounds per prompt. For each prompt, all nine replies had the same content and finish reason. Each run generated 255 tokens after the first token. The timings include cooling.

| Automatic policy | Target passes for 6,120 tokens | MTP accepted / proposed | Pooled decode |
| --- | ---: | ---: | ---: |
| Current | 2,846 | 2,737 / 4,216 | 162.1 tok/s |
| Keep the first guess and require 80% to try a second | 2,866 | 2,705 / 4,170 | 162.7 tok/s |
| Same thresholds, drop a first guess below 35% | 2,883 | 2,688 / 3,950 | 161.7 tok/s |

The second policy beat the current one on three of eight tasks. The third won on five. Moeon retained the existing policy. These figures describe cached coding requests with different histories. The fixed 4K and 16K measurements use different prompts.

#### Interactive text during image processing

The [overlap measurements](results/am4-image-concurrency.json) used a full-size 1,540 × 1,540 PNG and a 384-token coding stream, with two or more slots. The server can now give a different request two decoding steps between image layers. If the second prompt is short it can also read that prompt during the gap. A request for an image already being encoded waits for that projection.

| On the same build | Image first, wait for first coding text | Stream first, longest gap | Stream first, image elapsed |
| --- | ---: | ---: | ---: |
| `MOEON_INTERLEAVE=0` | 5.49 s | 5.22 s | 5.28 s |
| Default | 0.25 s | 0.20 s | 6.85 s |

These are single observations with cooling. The interleaved image took longer while the coding stream kept making progress. The stream-first answer matched byte for byte with interleaving on and off. In the image-first test, both coding replies ran to the 384-token limit and their text differed across schedules. The client checks that the stream produces text and that the image answer names the right color. It does not evaluate the code. Four simultaneous requests for the same green image used one projection. A fifth client received the correct arithmetic answer in 0.18 s.

To reproduce the streaming comparison, launch the [image server](setup.md#image-input) with at least two slots. Run each command once, restart with `MOEON_INTERLEAVE=0` and repeat in the same order.

```sh
python3 tools/interleave.py --image --long-first --tokens 384 --marker 715101
python3 tools/interleave.py --image --tokens 384 --marker 600232
```

The [image encoder](../crates/moeon-hip/kernels/vision.h) now packs high and low FP16 probability fragments back into each FP32 score row. This allows 256 queries per stripe with the same maximum scratch footprint. The value product uses one 16 × 16 tile per wave. On the largest input the projector took 6.69 s before and 3.66 s after, including 1.67 s and 0.27 s of cooling respectively. Subtracting those pauses gives 5.03 s and 3.40 s.

The [projection check](../examples/vision.rs) compared all 40,808,448 FP32 values across eleven input sizes. Every bit matched. It also checked two images while a second conversation advanced after each of 31 encoder stages. To compare a later change, set `MOEON_MODEL` and `MOEON_MMPROJ`, run `cargo run --release --example vision -- --save DIR` before the change with a new directory and use `--check DIR` afterwards.

Each server started from scratch for the [32K draft check](setup.md#keeping-older-live-kv-pages-in-ram). After the prompt warmup, each server ran depth zero, depth three and automatic depth, then repeated the sequence in reverse. Both builds returned identical choices, finish reasons and proposal counts. At `8580c11` automatic drafting accepted 142 of 164 proposals and ran at 150.4 tok/s pooled, compared with 121.5 at depth three and 94.3 with drafting off. After mixed image and text traffic, the draft settings still agreed within each run, but the reply differed between runs. The two interleaved runs processed different numbers of text steps during projection. Match the starting state and batch schedule when checking a kernel change.

### Full-window retrieval and edits

A million-token limit tells you what fits. To test a follow-up turn, [context.py](../tools/context.py) puts a six-digit code 5% of the way into a synthetic job log. It asks for the code, changes only the last instruction and asks for the same code prefixed with `PASS-`. Reasoning is off. Both answers have to match exactly and stop normally.

The [earlier AM4 runs](results/am4-full-window.json) and the [v0.1.0 check](results/am4-v010-release.json) used the default prefill profile, the Q8_0 draft head and the [long-context launcher settings](setup.md#keeping-older-live-kv-pages-in-ram). Both configurations allowed up to 8 GiB of live KV in RAM, kept at least the last 131,072 positions on the GPU and set `MOEON_CACHE_MIB=16384`. The latter limits how much history can be retained across requests. The default 512 MiB cannot retain a full window.

| Revision | Input tokens | First text, cold | Cold prefill, tok/s | Positions reused | New positions | First text after edit | Answers correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `6d9dc27` | 32,768 | 7.92 s | 4,138 | 32,512 | 258 | 309 ms | 2/2 |
| `6d9dc27` | 196,608 | 69.85 s | 2,815 | 196,352 | 258 | 391 ms | 2/2 |
| `6d9dc27` | 1,048,320 | 21 min 19 s | 820 | 1,048,064 | 258 | 1,326 ms | 2/2 |
| `b1eb35c` | 1,048,320 | 21 min 22 s | 818 | 1,048,064 | 258 | 1,066 ms | 2/2 |
| `61d7255` | 1,048,320 | 9 min 32 s | 1,834 | 1,048,064 | 258 | 645 ms | 2/2 |
| v0.1.0 | 1,048,320 | 9 min 29 s | 1,843 | 1,048,064 | 258 | 615 ms | 2/2 |

Each row covers one cold request and one edit. At `b1eb35c` the edit gathered selected KV rows directly from RAM. This avoided staging 7,280 MiB of complete layer data on that turn. The staging counter excludes the selected reads over PCIe. By `61d7255` the server could [exclude low-scoring keys](#adding-tokens-to-a-245760-token-history) during prefill. The three earlier million-token runs peaked at 8,190 MiB of live KV in RAM and 1,638 MiB of GPU index data. They spent 490, 482 and 167 seconds respectively pacing for temperature across both requests. Available system memory stayed above 19 GiB and swap usage did not increase.

Moeon v0.1.0 ran the [same test sequence](handoff.md#million-token-sessions-images-and-concurrency) with an 82 °C junction target, a local expert profile and the 283 W cap. Prefill and the edit included 192 seconds of cooling. RAM held 8,190 MiB of KV with 1,638 MiB of index data on the GPU. The server reduced GPU-resident expert slots from 4,872 to 2,880. Over the entire check the external monitor recorded an 88 °C junction peak and at least 21,235 MiB of available host RAM.

Four branches on this cached history returned the correct codes in 3.73 s total. The next test warmed a Rust prompt of 1,048,323 tokens and generated 128 tokens per draft setting with source lookup disabled. Reply and finish reason matched across all three settings. After the first token, throughput was 50.1 tok/s with drafting off, 73.1 at depth three and 84.9 at automatic depth. Automatic depth accepted 75 of 102 proposals. Each setting ran once.

The edit saved a long prefill because almost the whole prompt matched. Changing the system message or tool definitions near the beginning can lose that reuse. Retrieving one code in a repetitive log does not measure comprehension of a million tokens of source code.

The [capacity replay](../tools/replay.py) filled the last position with 1,048,448 cold prompt tokens and 128 generated tokens. All three runs used the same request and returned **no visible answer**. The first token was a reasoning token, and reasoning consumed the entire reply allowance. Rates include cooling.

| Revision | KV budget in RAM | First token | Prefill, tok/s | Decode, tok/s | Cooling, seconds | GPU expert slots at decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `223035d` | 8 GiB | 20 min 20 s | 860 | 24.8 | 443 | 3,715 |
| `b1eb35c` | 8 GiB | 22 min 59 s | 760 | 51.5 | 566 | 3,145 |
| `b1eb35c` | 0 | 22 min 51 s | 765 | 46.5 | 562 | 1,120 |

At `b1eb35c` the two prefill times were within 1% of each other. Streaming left room for 2,025 more GPU expert slots. Each row is a single run, and the middle run produced different reasoning from the other two. Two short, low-priority kernel compilations also overlapped its prefill. The decode rates therefore include variation from the generated sequence and expert routing. The [measurements](results/am4-full-window.json) include request and response hashes, intermediate memory use and pause times. No run increased swap usage.

A separate capacity replay at `61d7255` stopped when the external guard measured 89 °C at the junction. The last reported progress was 1,032,192 prompt tokens. This run has no final rate. The retrieval and edit test on the same build completed with a peak of 88 °C.

At `e3c082f` the [same capacity request](results/am4-capacity-82.json) completed with an 82 °C junction target, an 8 GiB spill budget and a 32-block GPU window. First token took 9 min 39 s. Prefill reached 1,812 tok/s and decode reached 64.0 tok/s. All 128 generated tokens went to reasoning again. Cooling took 216 s across the request, peak junction reached 87 °C, available RAM stayed above 21 GiB and swap usage did not grow. Both the build and the pacing target changed since the interrupted run.

#### Four branches of one cached log

The [branch check](../tools/branches.py) warmed a 65,536-token history and sent four extensions concurrently. Each client had to return a different letter followed by the same approval code. All sixteen replies across four builds matched. Every extension reused 65,280 or 65,536 positions. The [server settings](setup.md#keeping-older-live-kv-pages-in-ram) allowed 2 GiB of live KV in RAM and kept at least the last 4,096 positions in VRAM.

| Revision | Additional KV written to RAM | KV staged into VRAM | Time for all four replies |
| --- | ---: | ---: | ---: |
| `b1eb35c` | 315 MiB | 2,960 MiB | 1.226 s |
| `567ddb7` | 0 MiB | 1,160 MiB | 1.096 s |
| `3191591` | 0 MiB | 1,160 MiB | 1.068 s |
| `35ce735` | 0 MiB | 1,160 MiB | 0.643 s |

These are [single runs](results/am4-full-window.json) after priming. At `567ddb7` a branch that still has the original GPU pages can reuse another branch's immutable RAM copy. When the scheduler packs branches together, each layer of a shared host page needs only one transfer. Direct mapped reads are excluded from the staging counter. Request arrival order can affect how much work is shared. At `3191591` the tokenizer reused 60,867 tokens from unchanged text in each branch. The two earlier builds retokenized the entire message after the edit.

At `35ce735` each branch reused 65,280 cached positions. The server processed the first 499 of the 515 remaining positions once for the group. Each client then had 16 positions of its own. The `timings.shared_n` counter is included in `prompt_n`. Only `cache_n` comes from a previous request.

#### Streaming a coding reply during a long append

The [interleaving test](../tools/interleave.py) sent a 384-token coding request and extended a 131,072-token log by 16,384 tokens. The server reused 130,816 positions. It kept the newest eight 4,096-token blocks on the GPU and allowed 1 GiB of old KV in RAM. Each build ran both arrival orders once. Both replies had identical SHA-256 digests across all four runs.

| First request | Revision | First coding text | 95th percentile gap | Longest gap | Coding reply | Log reply |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Log | `a04e938` | 228 ms | 142 ms | 568 ms | 9.94 s | 9.01 s |
| Log | `35ce735` | 242 ms | 101 ms | 186 ms | 7.48 s | 9.92 s |
| Code | `a04e938` | 121 ms | 139 ms | 563 ms | 9.92 s | 9.00 s |
| Code | `35ce735` | 121 ms | 112 ms | 210 ms | 7.39 s | 9.81 s |

Letting the coding request run between batches of index queries reduced the longest pause between streamed text events by 63–67%. The log reply took 0.81–0.91 s longer. All times include cooling.

In [five separate groups of simultaneous edits](results/am4-long-concurrency.json), all 22 answers per build passed. Sharing reduced completion time for the four-client groups from 1.85–1.86 to 1.51–1.55 s with 4,096 additional tokens, and from 0.98 to 0.63 s with 512. The pair with 8,192 new tokens took 2.67 and 2.50 s. In the eight-client group the first request started too early to share any rows. Completion took 1.49 and 1.51 s.

#### Drafting with old KV pages in RAM

The `jobs-32k` prompt uses the same server with a 65,536-token context, image support loaded, a 1 GiB spill budget and a one-block GPU window. The diagnostic ran depths 0, 3 and automatic twice in that order. The first request had 32,279 new tokens. The next five reused the prompt. Each rate below is the mean of two decode rates for 128-token generations, excluding the first token.

| Fresh server | Draft off | Three proposals | Automatic |
| --- | ---: | ---: | ---: |
| Read old pages directly, `223035d` | 62.5 tok/s | 80.7 tok/s | 76.4 tok/s |
| Keep the index and gather selected KV, `42b9ea3` | 95.1 tok/s | 120.8 tok/s | 150.0 tok/s |

The six replies on each build had identical text across both builds. A second pair of runs with prior image traffic gave 68.0 and 142.9 tok/s at automatic depth. The replies again matched within and across the pair, but the two starting conditions produced different text. Compare builds with the same request history. The [public draft check](../tools/draft.py) warms the prefix first and reverses the order on alternate rounds to isolate generation.

#### Several conversations branching at once

The [branch test](../tools/branches.py) warmed distinct logs, then started clients together. Each client added text and asked for its own letter and the code from its log. The six batches below ran in order on one fresh server per build. Times include cooling and end at the last completed reply in each batch. Warming the logs is excluded.

| Log length | Added positions in log | Clients | Logs | Share only across the entire batch | Share within groups | Also retain fallback checkpoints |
|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 4,096 | 4 | 2 | 6.27 s | 3.18 s | 3.31 s |
| 8,192 | 8,192 | 4 | 2 | 10.86 s | 5.59 s | 5.80 s |
| 16,384 | 2,048 | 8 | 2 | 6.33 s | 1.95 s | 2.00 s |
| 16,384 | 4,096 | 6 | 3 | 18.49 s | 9.02 s | 4.82 s |
| 8,192 | 512 | 4 | 2 | 1.06 s | 0.75 s | 0.82 s |
| 32,768 | 512 | 4 | 1 | 0.70 s | 0.66 s | 0.62 s |
| **Total** | | **30** | | **43.71 s** | **21.16 s** | **17.37 s** |

All 90 replies were correct. In the six-client batch, the first two builds had evicted one log's checkpoint. Two clients had to start from position zero. The new [cache policy](design.md) retained the first 16,128 positions for every client in that batch. The [individual measurements](results/am4-grouped.json) include cache hits, shared positions and transfer counters. Each cell represents one run. The change to eviction mainly helped the case with missing checkpoints.

#### Concurrent requests with different draft depths

[`draft_batch.py`](../tools/draft_batch.py) runs each coding task alone at depth zero before sending the same prompts together. It rotates depths across clients and checks the text, finish reason, exact prompt cache hit, per-request token counts and the server's aggregate counters. Source lookup is off to isolate neural proposals. An automatic request may generate no proposals while the batch is busy.

The [two rounds on `61d7255`](results/am4-mixed-draft.json) matched all 36 solo replies. Each request had a 128-token budget. Times include queueing, cooling and HTTP for the simultaneous batch. This server had a 131,072-token context, eight slots, 4 GiB of prompt cache and 2 GiB for spilled KV.

| Clients | History | Matches | Accepted / proposed | Round 1 | Round 2 |
|---:|---|---:|---:|---:|---:|
| 2 | Short | 4/4 | 196/305 | 1.57 s | 1.29 s |
| 4 | Short | 8/8 | 413/674 | 2.78 s | 3.18 s |
| 8 | Short | 16/16 | 447/610 | 4.18 s | 4.34 s |
| 4 | 32,768 tokens | 8/8 | 444/625 | 3.17 s | 3.42 s |

On the cached 32K Rust prompt alone, automatic depth accepted 78 of 102 proposals in 49 target passes. The 127 tokens after the first ran at 161.4 tok/s, versus 92.7 with drafting off and 140.4 at depth two. This single cached task is sensitive to draft acceptance.

#### Adding tokens to a 245,760-token history

The [long-context search](design.md) in `9994977` uses integer estimates to rule out keys that cannot enter the top 2,048. It recomputes candidate scores in FP32 and repeats the full search if it cannot prove the result. The estimate never determines which of two tied keys wins.

The [paired measurements](results/am4-screen.json) used a checkpoint from a synthetic Rust log, 1 GiB of host KV, 128 hot experts per routed layer and GPU expert execution. For each extension the order was full search, filtered, filtered, full search. The means include the fork, a continuation from the middle, another from the end, three draft proposals and any cooling pauses. These are engine timings. They exclude HTTP and tokenization.

| New tokens | Full search | Filtered | Wall time saved |
|---:|---:|---:|---:|
| 128 | 269 ms | 234 ms | 13% |
| 258 | 347 ms | 313 ms | 10% |
| 512 | 483 ms | 418 ms | 13% |
| 1,025 | 761 ms | 614 ms | 19% |
| 4,096 | 2.366 s | 1.764 s | 25% |
| 16,384 | 9.520 s | 6.467 s | 32% |

Each comparison matched all 786,432 FP32 logits and three proposals bit for bit. The diagnostic build allowed filtering from 65,536 positions. Every measured extension exceeded the production minimum of 196,608. Separately, [`interrupt --long`](../examples/interrupt.rs) warmed 196,608 positions under the production settings and appended 16,384 more. With 239 interruptions, all 63,438,848 FP32 scores and three proposals matched uninterrupted execution.

For surviving candidates, two halves of one wave can each evaluate a key. On large uninterrupted batches the GPU stores the signed bytes in the temporary projection workspace. That frees space to group each lane's four FP16 values together, avoiding scattered reads when it revisits the candidates.

| New tokens after 245,760 | Original exact rescore | Two keys per wave | Also group the values |
|---:|---:|---:|---:|
| 4,096 | 1.775 s | 1.709 s | 1.666 s |
| 16,384 | 6.498 s | 6.262 s | 5.980 s |

These are [median wall times](results/am4-rescore.json) over four trials per setting in a separate run of the same extension test. All 24 trials matched all logits and proposals. The 16,384-token append took 8% less time with both changes.

#### Scoring cached keys during decode and verification

The [cached index kernels](../crates/moeon-hip/kernels/index.h) at `4722d75` evaluate four keys together. When one session verifies several proposals, the same keys serve consecutive queries. Each query still sees only its own history. A batch of unrelated sessions uses separate page tables and query offsets.

| History including current input | Query rows | Previous scorer | New scorer |
| ---: | ---: | ---: | ---: |
| 4,096 | 1 | 7.4 µs | 6.0 µs |
| 4,096 | 3 | 11.9 µs | 7.9 µs |
| 16,384 | 1 | 16.7 µs | 10.6 µs |
| 16,384 | 3 | 34.0 µs | 15.4 µs |
| 1,048,575 | 1 | 747.2 µs | 333.3 µs |
| 1,048,575 | 3 | 1,146.4 µs | 505.8 µs |

These are median device times for one scoring kernel on shuffled GPU pages. Selection, attention, the rest of the model and HTTP add more time. The [90 synthetic comparisons](results/am4-cached-index.json) covered both ordinary pages and a mix with compact index copies. Every FP32 score matched before timing. The [index example](../examples/index.rs) also checks mixed sessions, ties and the switch to sparse attention. Both prompt profiles reproduced their respective quick baselines, including 30 draft proposals each.

The [warm HTTP comparison](results/am4-long-draft.json) replaced the question at the end of a 131,072-token log with the Rust task from [draft.py](../tools/draft.py). Both servers had 990 MiB of KV pages in RAM and 198 MiB of compact indices in VRAM. All 12 replies had the same choice and finish reason. Rates in tokens per second cover the 127 tokens after the first. Each cell represents one run.

| Server | Off | Depth 1 | Depth 2 | Depth 3 | Depth 4 | Automatic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `35ce735` | 87.9 | 123.7 | 148.2 | 154.9 | 136.4 | 163.3 |
| `85fcf07` | 88.6 | 126.7 | 153.3 | 158.4 | 139.8 | 168.6 |

Automatic drafting accepted 82 of 105 proposals in 45 passes on each build. Depth four saved three more passes but needed 167 proposals. Source lookup was off. The newer build also changed the timing of concurrent admissions. Each server first answered all 14 branch questions correctly in bursts of four, two and eight requests. Repeated branches could reuse earlier answers' prompt checkpoints.

On the 1,048,320-token log at `61d7255`, four concurrent branches retrieved the correct code in 3.89 seconds total. The same [draft check](results/am4-long-draft.json) ran again after the Rust prompt warmup. All three 128-token responses matched, including the finish reason. Automatic depth was fastest in this one sequence. It verified 37 fewer proposals than depth three while needing four more target passes.

| Draft depth | Decode, tok/s | Target passes | Accepted | Proposed |
| --- | ---: | ---: | ---: | ---: |
| Off | 47.5 | 127 | 0 | 0 |
| Three | 67.2 | 47 | 80 | 138 |
| Automatic | 79.2 | 51 | 76 | 101 |

### AM4 prefill and generation

<a id="fast-prefill-and-decode-over-http"></a>

#### HTTP prefill and decode with Moeon

The [three-round replay at `a77dc71`](results/am4-http-phases.json) used a fresh server, the Q8_0 draft head, an 84 °C junction target and one second between requests. The six requests alternated between 4,096 and 16,360 tokens. Each had zero prompt cache hits and generated 128 reasoning tokens before reaching the limit. These measurements cover throughput. None produced visible text.

| Prompt tokens | Phase | Wall tok/s | Active tok/s | Cooling, ms |
|---:|---|---:|---:|---:|
| 4,096 | Prefill | 3,740 | 5,045 | 263 |
| 4,096 | Decode | 139.8 | 164.5 | 116 |
| 16,360 | Prefill | 3,653 | 4,838 | 1,097 |
| 16,360 | Decode | 144.1 | 167.2 | 134 |

Each column gives the median of the individual requests. Active rates exclude [cooling in that phase](setup.md#keeping-older-live-kv-pages-in-ram). Wall rates include it. Queue time is separate. Median time from sending the request to receiving the first token was 1.12 s at 4K and 4.50 s at 16K. Repeating the final 16K prompt with a shorter generation limit restored all 16,360 positions and delivered the first reasoning token in 18 ms.

For each solo request the two pause counters summed to the change in the server's cumulative pause time within 0.001 ms. A one-token completion and two simultaneous clients also exercised the counters. The [handoff](handoff.md) describes how to repeat the run and compare it with longer agent tasks.

<a id="fast-prefill-at-fixed-inputs"></a>

#### Moeon prefill with fixed inputs

The [paired prefill runs](results/am4-prefill-pairs.json) isolate two changes in `a04e938`. The large Q8 projections now reuse activation fragments across a 64-column step. In long recurrent batches, the GPU applies the output gate just before normalization, after the serial state updates. These two changes preserve the order of the floating-point operations for each output.

| Input tokens | Active tok/s before | Active tok/s after | Wall tok/s before | Wall tok/s after |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 5,062 | 5,139 | 3,673 | 3,764 |
| 16,360 | 4,805 | 4,931 | 3,743 | 3,828 |

These are median forward-pass rates on the AM4 profile at an 84 °C junction target. Wall time includes cooling. Active time subtracts the engine's cooling pauses. Each process cycled through the control four times and each of the three variants three times, restoring the initial expert placement between runs. The longer input repeats the fixed 4K fixture. All 13 passes at each length agreed on the final logit digest, resident rows, transfers, promotions and CPU assignments. Neither change alone improved median active throughput at 4K. The combination improved it by 1.5% at 4K and 2.6% at 16K. These runs exclude tokenization and HTTP overhead.

<a id="accurate-prefill-over-http"></a>

#### HTTP prefill with increased precision

The timings for `4da23cd` use the arithmetic available today in [Moeon (increased precision)](setup.md#choosing-a-prefill-profile) with `--prefill accurate`.

Build [`4da23cd`](results/am4-4da23cd-prefill.json) ran on the Ryzen 7 5700X and 283 W RX 7900 XTX using the AM4 profile above. A single client sent uncached prompts to a fresh local server over three rounds. The table shows medians including cooling. Generation starts after the first token. All 14 response digests, including warm-ups, matched the archived `531b1fb` run.

| Prompt tokens | Prefill, tok/s | First token, ms | Generation, tok/s |
| ---: | ---: | ---: | ---: |
| 44 | 261.2 | 190 | 152.1 |
| 1,058 | 1,806.0 | 588 | — |
| 4,096 | 2,742.7 | 1,520 | 152.5 |
| 16,360 | 2,601.9 | 6,317 | 147.4 |

The 1,058-token code prompt requested a single output token. The GPU junction pacing target was 84 °C, the CPU target was 85 °C and the peak junction reading was 86 °C. Large prompts now wait for the GPU at least every second large checkpoint so queued work cannot postpone cooling for a full layer. The [earlier HTTP suite](#accuracy-and-speed-on-am4) used 70 °C. Both the engine and pacing changed between those runs. This short check leaves sustained performance and client scaling open.

#### How much do the rounding corrections cost?

A separate fixed-input test varied which [FP16 rounding residuals](precision.md#what-changed-in-the-standard-build) contributed to the large Q8_0 projections in the first 20 blocks. The three tests that dropped one or both corrections kept the same packing and FP32 partial sums. The last used the ordinary later-block kernels for both large projections and grouped MXFP4 experts, which also changes accumulation order. All variants kept the attention corrections. Only the standard path shipped in that revision.

| Prefill calculation | Active 4K, tok/s | With cooling, tok/s | FP64 top-1 matches / 11,520 | Top choices changed vs standard | Mean KL, nats |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 3,398 | 2,516 | 11,503 | 0 | 0.0000422 |
| Round inputs only | 3,833 | 2,810 | 11,450 | 69 | 0.0003350 |
| Round weights only | 3,821 | 2,820 | 11,451 | 67 | 0.0003324 |
| Round both | 4,150 | 3,048 | 11,444 | 74 | 0.0003608 |
| Ordinary panels and experts | 4,919 | 3,598 | 11,451 | 68 | 0.0003560 |

The [individual runs and per-set results](results/am4-4da23cd-prefill.json) use a single diagnostic build based on `700e435` with the new pacing. The test interleaved four controls with three runs per variant and restored the initial expert placement for each 4,096-token replay. Active time excludes explicit cooling pauses. These back-to-back replays can change expert routes when the scores differ.

A separate accuracy check scored the last 384 positions of each of the [30 reference texts](precision.md#results-on-30-texts). The standard path in the diagnostic build reproduced all 3,019,898,880 archived FP32 scores. Every experimental variant changed greedy choices. Rounding just the activations also raised mean KL on the cross-check set to 0.0005413 nats, above the 0.0005 limit. These tests measure numerical fidelity to the quantized weights. They cannot establish the quality of generated answers.

On the [four texts also scored with Pyroclast 0.6.3](precision.md#four-fixed-texts-on-am4), standard moeon and Pyroclast agreed directly on 1,528 of 1,536 top choices. Against FP64, standard moeon matched 1,535, Pyroclast matched 1,527 and the ordinary panels and experts variant matched 1,525. The last variant changes how moeon handles rounding. Pyroclast also differs in attention, routing and other operations.

### Pyroclast 0.6.3 on AM4

The comparison used [upstream Pyroclast at `4342abb`](https://github.com/AlienTekOrigin/Pyroclast/tree/4342abbb6a2b88ce3113271adae40358f38be56d) built for the RX 7900 XTX without source changes. It identifies itself as 0.6.3. The test used the same Ryzen 7 5700X, 96 GiB DDR4-3200, 283 W cap, Uncensored MXFP4_MOE weights, Q8_0 draft and local expert histogram as the [standard moeon run](#http-and-agent-results-on-aa827b9).

These are medians from [three rounds per configuration](results/am4-pyroclast-063.json). All four columns use one configuration each. The first three configurations allowed 65,536 tokens of context. Only the eight-client bursts ran more than one stream at a time. Each configuration started with a fresh server. The client waited four seconds after each request or burst. The [clients](#comparing-the-previous-engine) sent identical prompts with zero cached tokens in the sequential speed tests. Generated text and output lengths differed. Generation counts tokens after the first token. The combined rate includes the prompts and all 1,024 output tokens.

| Median | moeon `aa827b9` | Pyroclast, 8 slots | Pyroclast, 1 slot | Pyroclast, previous settings |
| --- | ---: | ---: | ---: | ---: |
| 1,058-token code prefill, tok/s | 1,957 | 2,158 | 2,094 | 2,064 |
| 4K prefill, tok/s | 5,013 | 4,204 | 3,561 | 3,613 |
| 16K prefill, tok/s | 5,035 | 4,516 | 4,011 | 3,917 |
| 4K first token | 845 ms | 1,009 ms | 1,177 ms | 1,162 ms |
| 16K first token | 3.279 s | 3.663 s | 4.111 s | 4.218 s |
| Short generation, tok/s | 141.4 | 148.4 | 149.0 | 154.2 |
| 4K generation, tok/s | 138.8 | 129.5 | 136.8 | 136.4 |
| 16K generation, tok/s | 135.0 | 129.1 | 126.5 | 126.6 |
| Eight clients combined, tok/s | 288.8 | 169.9 | — | 180.3 |

The first two columns are the closest match. Both had eight slots and a 16,384-token batch limit. The benchmark wrapper for Pyroclast used the same GPU and CPU targets as Moeon. The AM4 launcher configured 4,872 permanent expert slots. Pyroclast loaded 4,891 with eight chat slots and 4,957 with one. The final column used 524,288 tokens of context, eight chat slots, 4,885 resident experts and the supported subset of the [older AM4 fork's settings](#comparing-the-previous-engine). The exact flags are in the results file. The fork's earlier 157.4 tok/s at 4K came from a different build, so this comparison cannot isolate a version change.

Moeon paces work inside the engine, with extra headroom on long prompts. The external wrapper paused the unmodified Pyroclast process while already queued GPU work could continue. The first one-slot attempt hit the external thermal cutoff during the first 16K prefill. The table excludes that attempt. For the last two columns, the wrapper used [lower pause thresholds](results/am4-pyroclast-063.json). All times include cooling. Those changes make the one-slot and previous-settings results unsuitable for isolating the cost of a slot or the effect of a specific tuning flag.

Across all nine individual replies, Moeon generated 138.9 tok/s after the first token of each reply. Pyroclast generated 133.9, 136.5 and 136.7 tok/s in the table’s order. Both eight-slot Pyroclast runs and the Moeon run passed all 12 correctness checks. The one-slot test only measured speed. Swap use stayed flat across the completed Pyroclast runs.

### Accuracy and speed on AM4

The [standard build at `77b46d1`](results/am4-77b46d1-accuracy.json) met the [top-1 and KL limits](precision.md#accuracy-requirements) on six sets in both modes. Decode matched 1,536/1,536 (100.00%) first choices on the original set, 1,149/1,152 (99.74%) on the additional set and 1,535/1,536 (99.93%) on the held-out texts. See the [paired loss analysis](precision.md#checking-the-loss-increase) for the increase on the four held-out texts and the 12-text follow-up. The earlier standard build missed the additional decode threshold by one choice. On the separate 404-position diagnostic, matches rose from 401 to 404 and mean KL fell from 0.0008255 to 0.0000453 nats.

The [corrections](precision.md#what-changed-in-the-standard-build) change scores and can change generated text. The first step improved GPU activations and retained rounding residuals for early Q8_0 projections. The final step shortened the Q8_0 partial sums, retained more precision in grouped MXFP4 experts and attention, and used current FP32 keys for the sparse attention index. The engine keeps a 16-bit KV cache.

The public [precision tool](precision.md#replaying-a-text) ran with a fresh engine for each of 61 captures. All 6,145,703,936 FP32 scores matched the prototype selected before scoring the held-out texts. Tests of 321- and 4,097-token inputs matched another 33,554,432 FP32 scores across both modes. For the separate long-context comparison, the GPU guard stopped a mixed run at 89 °C with a 76 °C junction target. Rerunning from scratch at a 66 °C target, mixed CPU/GPU and GPU-only repeats on the final build reproduced all 29,884,416 FP32 logits, 300 draft proposals and the recorded expert traffic.

A [quick replay](precision.md#quick-check-for-performance-changes) matched 12,845,056 FP32 logits, three greedy choices and 30 draft proposals in 39.09 seconds including loading and cleanup. The same check rejected a baseline saved before the final numerical correction.

The [workspace checks](../examples/workspace.rs) ran with batch limits of 4,096 and 16,384. Across both, temporary expert storage preserved 60,030,976 FP32 scores and 592 draft proposals. The [long smoke test](../examples/smoke.rs) retrieved the requested value after 2,425 input tokens and restored all 16 split positions bit for bit. Batch shape still matters. Running a prompt alone versus packed or split changed individual scores by up to 0.00022125 or 0.00012112, respectively. The [cached HTTP comparison](../tools/compare.py) matched all 24 replies with and without speculation.

#### Identical input replay

The [replay results](results/am4-77b46d1-replay.json) include three runs of each build, rotating their order across rounds. Each consumes the same 4,096 prompt tokens, then replays 193 fixed steps with 521 target rows and 404 committed tokens. All runs used the same AM4 workers, Q8_0 MTP, `--hot 174`, 16K batch limit, 512 MiB reserve, default 79 °C junction target and 85 °C CPU target. The drafter runs at each step. The replay fixes the target inputs and how many tokens to keep, so changes in answer length cannot explain the timing differences. Wall times include cooling. Active times exclude engine pauses.

| Median | Earlier `aa3a5ea` | First correction `5e43d3d` | Final `77b46d1` | Final vs earlier |
| --- | ---: | ---: | ---: | ---: |
| Prompt, ms | 934.6 | 1,339.9 | 1,846.8 | +97.6% |
| Prompt, tok/s | 4,382.4 | 3,056.9 | 2,217.8 | −49.4% |
| Active prompt, tok/s | 5,234.2 | 3,776.4 | 2,638.0 | −49.6% |
| Generation, tok/s | 149.23 | 142.68 | 139.62 | −6.4% |
| Active generation, tok/s | 150.67 | 150.54 | 150.42 | −0.2% |
| Active target pass, ms | 12.650 | 12.658 | 12.673 | +0.2% |
| Active draft token, ms | 1.231 | 1.245 | 1.239 | +0.6% |

The active prefill change from the first correction to the final one was −30.1%. The corresponding change in active generation was −0.1%. These differences cover three runs per build on one machine.

The active decode ranges overlapped. `aa3a5ea` reached 150.23–151.25 tok/s and `77b46d1` reached 150.06–150.54 tok/s. With cooling included the ranges were 149.03–150.53 and 133.17–141.01 tok/s. Retain the cooling time when estimating how long a user waits.

#### Where prefill time went

The [diagnostic timings](results/am4-77b46d1-replay.json) cover the same 4,096 tokens at a 78 °C GPU target. With `MOEON_TRACE=1` the intervals ending in `panel_split` accounted for 811.1 ms of GPU stream time. An interval includes work since the previous timestamp. Some of that work is packing or waiting.

A separate run with `MOEON_PROFILE_MIN=320` synchronized after individual launches. The compensated products (`panel_split`) took 763.5 ms. Packing inputs (`panel_split_x`) took 26.7 ms and packing weights (`panel_split_w`) took 18.5 ms. The two compensated expert kernels `staged_split_up` and `column_split` took 88.1 and 83.9 ms. These are single measurements with extra synchronization. Use them to prioritize experiments, then measure the complete prompt again with both timers off.

#### Checking a speed change in isolation

Between `2d62641` and `5e43d3d` the early Q8_0 projection tile grew from 32 to 64 input rows per wave with the same accumulation order. The two shapes matched bit for bit across 29,884,416 FP32 scores and 300 draft proposals in mixed CPU/GPU and GPU-only runs. The CPU job and expert copy counts also matched. This comparison predates the final corrections.

| GPU target | Active prefill, 32 → 64 rows | Prefill including cooling, 32 → 64 rows | Active generation, 32 → 64 rows |
| --- | ---: | ---: | ---: |
| 80 °C | 3,758.7 → 3,830.0 tok/s | 3,480.8 → 3,145.0 tok/s | 150.7 → 150.6 tok/s |
| 84 °C | 3,734.4 → 3,824.3 tok/s | 3,734.4 → 3,808.0 tok/s | 150.5 → 150.6 tok/s |

The larger tile increased active prefill throughput. With cooling included, prefill slowed at the 80 °C target and sped up at the earlier 84 °C target. Each cell compares medians of three runs.


#### Live HTTP results

Both builds ran the full [201-request suite](results/am4-77b46d1.json) with the [AM4 settings](#am4-profile), an 85 °C CPU target and an explicit **70 °C GPU junction target**. The first attempt on `77b46d1` at 84 °C returned no timings or text on the first 16K request. The supervisor observed 88 °C and did not trip. The cause was not recorded. At 78 °C the supervisor stopped the second 16K request at 89 °C. Both incomplete attempts are excluded. The lower GPU target applied only to these tests. The engine and supervisor limits stayed unchanged.

The [older 84 °C results](#standard-profile-verification-on-am4) use less cooling. Both builds started cooling large prompts three degrees below the configured junction target, or earlier when the fans were idle. Use the paired measurements below to judge the change. The two builds spent 48.19 and 52.62 seconds cooling across their respective suites. The medians include cooling. Pooled generation divides all tokens after the first token of each of the nine single replies by the corresponding total decode time. Eight clients ran in three bursts with four seconds between them.

| Metric | `dcca809` rerun | `77b46d1` | Change |
| --- | ---: | ---: | ---: |
| 44 tokens, prefill, tok/s | 256.5 | 250.7 | −2.2% |
| 44 tokens, first token, ms | 193.5 | 196.7 | +1.7% |
| 44 tokens, generation, tok/s | 91.2 | 93.7 | +2.8% |
| 1,058 tokens of code, prefill, tok/s | 1,681.1 | 1,279.4 | −23.9% |
| 1,058 tokens of code, first token, ms | 631.4 | 829.2 | +31.3% |
| 4,096 tokens, prefill, tok/s | 2,900.1 | 1,633.7 | −43.7% |
| 4,096 tokens, first token, ms | 1,445.6 | 2,532.2 | +75.2% |
| 4,096 tokens, generation, tok/s | 85.6 | 86.3 | +0.8% |
| 16,360 tokens, prefill, tok/s | 2,852.5 | 1,792.6 | −37.2% |
| 16,360 tokens, first token, ms | 5,810.2 | 9,197.7 | +58.3% |
| 16,360 tokens, generation, tok/s | 79.4 | 77.2 | −2.8% |
| Pooled generation, tok/s | 86.10 | 85.52 | −0.7% |
| Eight clients combined, tok/s | 191.96 | 188.83 | −1.6% |

The reply digests matched `dcca809` in 20 of 26 sequential requests and 14 of 24 concurrent streams. Different replies can change expert traffic, draft acceptance and time spent decoding. Permanent expert slots stood at 4,550 after the first 50 requests and 4,615 after the full suite.

All 12 sanity checks, 126 workflow turns, 18 exact rewrites and the Pi and Hermes tool calls passed. Median workflow times with one, two and four clients were 1.72, 3.04 and 4.80 seconds. For `77b46d1` the supervisor recorded peaks of 88 °C GPU junction and 67.1 °C CPU, with 0 MiB of swap growth.

A separate [HTTP replay](#repeatable-http-measurements) used two fresh starts of the same `77b46d1` server with the 70 °C GPU target. Two rounds per start, a 128-token limit and a four-second pause produced 24 uncached requests per run. All request and reply digests, token counts and finish reasons matched. Median 4K generation still varied from 100.1 to 96.2 tok/s. Repeat small timing gains before drawing conclusions.

### Precision checks on AM4

The following measurements and the [original four-text comparison](precision.md#four-fixed-texts-on-am4) predate the correction above. They distinguish agreement with llama.cpp and Pyroclast from agreement with the independent CPU calculation. The [accuracy testing guide](precision.md#replaying-a-text) explains how to record and compare the scores.

For the comparison with the upstream build above, both engines received the same 4,499 token IDs from a record summary and a recorded continuation. Each engine processed 4,095 tokens together and then one token at a time. The replay saved all 262,144 scores after each step, starting at a context length of 4,096. It bypassed chat formatting, sampling and speculation. Forcing the same history prevents one disagreement from changing the inputs at later positions.

The highest-scoring tokens agreed at 400 of 404 positions (99.0%). At all four disagreements the same two tokens traded first and second place. This measures agreement on one sequence. To decide which scores are closer to the model computation, compare both with an independent implementation using the same decoded weights and higher-precision arithmetic. For a performance change within moeon, the [precision rule](../README.md#accuracy-first) requires an exact match against the unchanged build.

A second comparison replayed the same IDs in llama.cpp `b13762` on the eight-core AVX2 CPU backend with Flash Attention enabled and weight repacking disabled. Only the requested key and value cache types changed. Both runs used the same quantized GGUF weights. The mixed CPU/GPU moeon replay used 4,648 resident slots (`--hot 166`). The saved scores from `6909c4a` match the earlier moeon replay bit for bit.

| Replay | Same choice as llama.cpp, FP16 cache | Same choice as llama.cpp, FP32 cache | Mean probability distance, FP16 / FP32 |
| --- | ---: | ---: | ---: |
| moeon | 401/404 (99.26%) | 399/404 (98.76%) | 1.284% / 1.428% |
| Pyroclast 0.6.3, original capture | 401/404 (99.26%) | 400/404 (99.01%) | 1.501% / 1.550% |

For context, 99% agreement on this replay allows up to four different choices per column. The two llama.cpp runs differed on six positions. Pyroclast picked a different token at one position on a repeat run with the same launch settings. Probability distance is the mean total variation distance between next-token distributions, calculated over the entire vocabulary at each position. It measures how much probability mass moved, even when the winner stayed the same.

A separate CPU evaluator decoded the GGUF weights and computed the first 16 predictions in FP64. Both moeon and Pyroclast agreed with all 16 winners. These short histories precede the 404 positions above and cannot settle their disagreements.

The FP64 evaluator then processed the **entire 4,499-token history**. It computed the projections, recurrent state, attention, expert selection and KV cache in double precision. It retained the quantization in the supplied weights and converted the final scores to FP32 for storage. On 191 queries in block 22, more than one key tied at the sparse attention cutoff. Resolving those ties by position or by GPU lane order gave the same 404 winners.

| Output compared with FP64 | Same first choice | Mean KL in nats | Change in next-token loss, nats/token |
| --- | ---: | ---: | ---: |
| moeon, AM4 | 401/404 | 0.000825 ± 0.000097 | +0.000143 ± 0.001155 |
| Pyroclast 0.6.3, original capture | 401/404 | 0.001473 ± 0.000223 | −0.002282 ± 0.001560 |
| Pyroclast, same settings repeated | 402/404 | 0.001820 ± 0.000227 | −0.000126 ± 0.001627 |
| llama.cpp, FP16 cache | 400/404 | 0.002720 ± 0.000282 | −0.001540 ± 0.001992 |
| llama.cpp, FP32 cache | 399/404 | 0.002666 ± 0.000310 | −0.002053 ± 0.002021 |

Of the four positions where moeon and the original Pyroclast capture differed, FP64 chose Pyroclast's token at positions 61 and 133 and moeon's at 195 and 274. Both missed position 24. Across the full vocabulary, moeon had the smallest mean KL divergence from FP64 on this sequence.

KL uses the FP64 distribution as the reference. The loss column subtracts the reference negative log-likelihood from each engine's loss on the recorded next token. A positive change means the engine assigned less probability to the continuation on average. Only 403 positions had a following token. The ± values give standard errors over positions, which share context. This recorded continuation alone cannot establish differences in answer quality.

### FP32 timing on AM4

The [FP32 verification build](precision.md#using-the-fp32-profile) came closer to the [FP64 calculation on seven texts](precision.md#accuracy-with-the-fp32-profile). Its largest cost was reading a prompt. The following measurements use the same release code at `dcca809`, a 16,384-token batch limit, the Q8_0 draft and the same AM4 hardware as above. Both builds used a 72 °C junction target and 85 °C CPU target. The launcher normally leaves the GPU target at 79 °C. The separate three-round HTTP suite used an explicit 84 °C setting. Compare rates within each table.

#### Fixed 4K replay

The benchmark alternated profiles for three runs each, starting with FP32. Each run processed 4,096 prompt tokens, then replayed 193 verification steps with 521 target rows and 404 committed tokens. The prompts and retained tokens were fixed. Model loading and warmup are excluded. The [individual measurements](results/am4-fp32.json) include cooling, active time and resident slot counts.

| Median | Standard | FP32 |
| --- | ---: | ---: |
| 4K prefill time | 1.275 s | 8.729 s |
| Prefill including pauses, tok/s | 3,212.0 | 469.3 |
| Decode including pauses, tok/s | 105.97 | 99.09 |
| Decode excluding pauses, tok/s | 143.30 | 140.88 |
| Target pass excluding pauses | 13.265 ms | 13.523 ms |
| Draft pass excluding pauses | 1.295 ms | 1.357 ms |

The FP32 profile took 6.84 times as long to read the prompt. Active decode throughput fell by 1.7%. With cooling, it fell by 6.5%. The median decode pause increased from 0.993 s to 1.204 s over the 404 tokens.

At `--hot 174` both builds started with 4,872 permanent expert slots. Reserving 512 MiB left 4,808 for standard and 4,847 for FP32. The FP32 profile omits the FP16 panels and uses a larger KV cache. The numbers include any change in placement. After decode the standard build borrowed 538 temporary slots and the FP32 build borrowed 500. Fixed verification counts cannot predict how many proposed tokens the target will accept on a new reply.

#### Local HTTP comparison

The [public replay](../tools/replay.py) ran against a fresh server for each build with `--hot 166`. These are medians of just two rounds with uncached prompts, four seconds between cases and up to 128 output tokens per reply. Generation rates exclude the first token. The eight-client rate includes the full bursts.

| Median | Standard | FP32 |
| --- | ---: | ---: |
| 4K prefill, tok/s | 3,257.0 | 459.1 |
| 16K prefill, tok/s | 3,177.8 | 408.6 |
| 4K first token | 1.284 s | 8.946 s |
| 16K first token | 5.191 s | 40.063 s |
| Short generation, tok/s | 102.4 | 96.6 |
| 4K generation, tok/s | 104.4 | 92.4 |
| 16K generation, tok/s | 105.3 | 86.1 |
| Eight clients combined, tok/s | 200.1 | 177.0 |

Across the two profiles, 13 of 24 streams had matching content digests, token counts and finish reasons. The two code probes requested a single token each and both matched. All six longer single-stream replies differed. Eleven of 16 concurrent streams matched. The permanent expert counts after each case ranged from 4,586 to 4,648 for standard and 4,619 to 4,648 for FP32. Different continuations, placement and scheduling affect these rates.

In a separate [cached prompt check](../tools/compare.py), all 24 choices within each build matched its first target-only result for that case. The six cases covered both target-only and speculative generation in alternating order. Their cached replies also agreed across the two profiles. These comparisons do not guarantee identical answers on other prompts.

### Standard profile verification on AM4

The standard build at `dcca809` ran the [201-request suite](results/am4-dcca809.json) again. The settings matched [the earlier run on `e487731`](results/am4-e487731.json), including `--hot 174`, 84 °C GPU junction and 85 °C CPU targets. The reply digests matched for all 26 sequential requests and all 24 concurrent streams, compared by round and client. The expert traffic counters also matched for every sequential request and each of the three bursts. Both runs had 4,550 permanent expert slots after these 50 requests and 4,615 after the full suite.

| Median over three rounds | Short | 4K | 16K |
| --- | ---: | ---: | ---: |
| Generation, tok/s | 150.9 | 147.1 | 149.8 |
| Prefill, tok/s | 257.4 | 5,023.5 | 5,087.9 |
| First token | 191 ms | 842 ms | 3.250 s |

Across all nine single replies, generation after the first token averaged 149.9 tok/s. Eight simultaneous clients reached a median of 293.95 tok/s combined with four seconds between bursts. The median wall times for the workflows with one, two and four clients were 1.19, 1.91 and 2.67 seconds. The run passed all 12 sanity checks, 126 workflow turns, 18 exact file rewrites and the Pi and Hermes tool checks. Cooling totaled 0.634 seconds across the suite. Peak temperatures were 86 °C GPU junction and 75.6 °C CPU, with 0 MiB of swap growth.

#### Continuous load with eight clients

The [timed eight-client replay](#repeatable-http-measurements) ran repeatedly against a fresh server with no gaps between bursts and a 128-token cap per request. The [ten-minute run](results/am4-dcca809-sustained.json) completed 984 uncached requests in 123 bursts and returned 122,104 tokens in 601.73 seconds, **202.9 tok/s combined**. This includes prompt processing, cooling, client overhead and completion of the final burst. The prompts differ from the three-round suite above.

Cooling accounted for 148.87 seconds (24.7%). Excluding those pauses gives 269.6 tok/s. The supervisor observed peaks of 87 °C GPU junction, 81.8 °C CPU and 1,585 GPU fan RPM with 0 MiB of swap growth. The engine recorded a CPU peak of 81.8 °C, below its 85 °C threshold. Its [cooling pauses](../crates/moeon-core/src/thermal.rs) were triggered by GPU readings. Each interval below ends at the completed burst closest to the minute boundary. Temperatures in the table come from samples about 0.1 seconds apart.

| Minute | Tokens | Combined tok/s | Cooling, seconds | Peak CPU, °C | Peak GPU junction, °C |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16,072 | 271.1 | 1.53 | 78.6 | 86 |
| 2 | 14,632 | 243.6 | 6.16 | 80.0 | 85 |
| 3 | 13,920 | 226.1 | 10.08 | 80.6 | 85 |
| 4 | 12,896 | 211.8 | 13.04 | 81.0 | 85 |
| 5 | 12,288 | 204.7 | 14.74 | 81.2 | 85 |
| 6 | 11,664 | 193.8 | 16.45 | 81.8 | 85 |
| 7 | 10,744 | 185.6 | 17.77 | 81.6 | 85 |
| 8 | 11,056 | 175.3 | 21.64 | 81.5 | 85 |
| 9 | 9,008 | 164.3 | 21.06 | 81.6 | 85 |
| 10 | 9,824 | 153.7 | 26.41 | 80.5 | 85 |

The first 85 bursts used the same prompts as the [earlier ten-minute run](#ten-minutes-with-eight-clients-on-1a92b98). Matching by run ID and client, 562 of 680 streams had the same content digest, length and finish reason. The number of permanent expert slots differed after every burst. The two runs also used different engine revisions and CPU temperature thresholds, so the comparison cannot isolate the effect of any one change.

### Single-stream decode kernel optimizations on AM4

Nine kernel and runtime commits (`bd14370` through `e487731`, plus `dd25cbb` updating [the head check](../examples/head.rs)) targeted single-stream decode latency on the AM4 host (Ryzen 7 5700X, 96 GiB DDR4-3200, RX 7900 XTX at 283 W, ROCm 7.1, Clang/LLD 21). The fixed-placement checks matched every saved score. [Live HTTP replies](#live-output-comparison) changed when the server had more memory available for experts.

#### Fixed-input 4K decode progression

Each stage was timed on the same [404-token 4K continuation](#timing-the-same-404-token-continuation) (193 verification steps, 521 rows, 174 permanent slots per routed layer, 16,384-token batch limit, identical placement) and verified against the unchanged `ebed6b8` baseline. Rates below exclude prompt processing and cooling.

| Commit | Summary | Active 4K decode | Target pass | Draft pass |
| --- | --- | ---: | ---: | ---: |
| `ebed6b8` | Unchanged baseline | 140.63 tok/s | 13.546 ms | 1.335 ms |
| `bd14370` | Global address space (`0` flat loads across HIP kernels), 256-entry direct-mapped kernel cache ([lib.rs](../crates/moeon-hip/src/lib.rs)), async pinned table uploads (`58.6 → 4.7 µs`) | 142.16 tok/s | 13.406 ms | 1.315 ms |
| `d2a46cf` | `v_perm_b32` `h2` MXFP4 unpack ([vector.h](../crates/moeon-hip/kernels/vector.h)), load-first `packed_row`, fused draft MQA projections | 142.89 tok/s | 13.338 ms | 1.298 ms |
| `77b204e` | Single-barrier fused CPU sparse expert UP + L1-hot mask + DOWN ([host.rs](../crates/moeon-core/src/engine/host.rs)) with dual-line prefetch ([columns.rs](../crates/moeon-router/src/host/columns.rs)) | 142.52 tok/s | — | — |
| `89d48c7` | Lossless BF16 router gates (freeing 91 MiB VRAM) and fused parallel per-token `twin_bf16_route_1..4` ([routing.h](../crates/moeon-hip/kernels/routing.h)) | 143.71 tok/s | 13.203 ms | — |
| `e3211b4` | `Rows=1` Q8 decode kernels (`gdp1..4`, `mqa_proj1..4`, `mqa_kv1..4`, `q8_r1_1..4`, `head3`), unsigned `u32` `head1..4`, fused `duo_write1..4` eliminating 72 `write_streams` launches | 146.04 tok/s | 12.959 ms | — |
| `1b2d3fa` | Fused `duo_wr1..4` eliminating 72 `read_streams` launches, `delta_short_norm` eliminating 32 `norm_values` launches, bit-exact `append_kv_norm` ([attention.h](../crates/moeon-hip/kernels/attention.h)), Q-hoisted `attend_two` through 48 splits | 148.88 tok/s | 12.784 ms | 1.272 ms |
| `0d3a254` | Fused `column_parts_sum` ([columns.h](../crates/moeon-hip/kernels/columns.h)), target `gather_hidden` bypass + `text_max_compact` ([compact.h](../crates/moeon-hip/kernels/compact.h)), and 7 serial MTP draft fusions ([draft.h](../crates/moeon-hip/kernels/draft.h)) | 149.31 tok/s | 12.785 ms | 1.232 ms |
| `d323c7a` | Fused `delta_filter_norm` ([recurrent.h](../crates/moeon-hip/kernels/recurrent.h)) eliminating all 32 `advance_filter` launches, multi-token `attend_one/two/four_reduce` ([split.h](../crates/moeon-hip/kernels/split.h)), VRAM-only `combine_expand_direct1..4` ([packed.h](../crates/moeon-hip/kernels/packed.h)), `paired_up` from `pairs >= 1` | 149.57 tok/s | 12.745 ms | 1.247 ms |
| `e487731` | Fused `center_mquery1..4` ([packed.h](../crates/moeon-hip/kernels/packed.h)), `q8_rows` shrink and 8-wave single-token election in `twin_bf16_route_1..4` | 149.52 tok/s | 12.767 ms | 1.228 ms |

Active 4K decode rose by **+8.9 tok/s (+6.4%)** on identical placement, with mean target pass time reduced by **5.9%** (`-0.80 ms`) and mean MTP draft time reduced by **8.0%** (`-107 µs`). Fixed-input 4K prefill also rose from 5,173.6 to 5,232.2 tok/s.

#### Bit-exact verification

On `e487731` / `dd25cbb`, all fixed-input logits matched the unchanged `ebed6b8` baseline with zero bit differences across **135,790,592 FP32 scores**:

* GPU-only fixed replay: 13,107,200 FP32 logits and 132 draft proposals matched bit for bit (peak 58.8 °C CPU, 84 °C GPU junction).
* Mixed CPU/GPU fixed replay: 16,777,216 FP32 logits, 168 draft proposals and recorded traffic counts matched bit for bit (peak 59.3 °C CPU, 79 °C GPU junction).
* Single-token 4K continuation: 105,906,176 FP32 scores across 404 decode steps matched bit for bit (peak 64.5 °C CPU, 76 °C GPU junction).
* Workspace checks: `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, 96 CPU tests, 16 Python tests, and all 14 GPU kernel verification examples (`combine`, `columns`, `verify`, `recurrence`, `tiles`, `streams`, `wide`, `attention`, `split_attention`, `router`, `short_routing`, `checkpoints`, `head`, `vectors`) passed with zero bit errors.

#### Three-round HTTP and agent results on `e487731` / `dd25cbb`

The full [201-request AM4 HTTP suite](results/am4-e487731.json) ran under the same launcher settings (`--hot 174`, 16,384-token batch limit, Q8_0 MTP, 84 °C GPU junction target, 85/84 °C CPU pacing). Medians below cover three rounds and include cooling.

| Median | moeon `aa827b9` | Pyroclast 0.6.3 (8 slots) | Pyroclast 0.6.3 (1 slot) | moeon `e487731` / `dd25cbb` |
| --- | ---: | ---: | ---: | ---: |
| 1,058-token code prefill, tok/s | 1,957 | 2,158 | 2,094 | 1,976 |
| 4K prefill, tok/s | 5,013 | 4,204 | 3,561 | 5,074 |
| 16K prefill, tok/s | 5,035 | 4,516 | 4,011 | 5,243 |
| 4K first token | 845 ms | 1,009 ms | 1,177 ms | 833 ms |
| 16K first token | 3.279 s | 3.663 s | 4.111 s | 3.147 s |
| Short generation, tok/s | 141.4 | 148.4 | 149.0 | 153.5 |
| 4K generation, tok/s | 138.8 | 129.5 | 136.8 | 147.9 |
| 16K generation, tok/s | 135.0 | 129.1 | 126.5 | 149.9 |
| Pooled 9-reply single decode, tok/s | 138.9 | 133.9 | 136.5 | 150.4 |
| Eight clients combined, tok/s | 288.8 | 169.9 | — | 289.8 |

Across all nine individual replies, pooled generation rose from 138.9 to **150.4 tok/s** (+8.3% vs `aa827b9`, +12.3% vs 8-slot Pyroclast 0.6.3) with 0.028 s total cooling across those nine requests and 0.000 s median per-request cooling. All 12 sanity checks, 126 workflow turns (1-, 2- and 4-client medians **1.18, 1.91 and 2.66 s**, down from 1.21, 1.98 and 2.79 s), 18 exact rewrites and live Pi and Hermes checks passed. Eight-client bursts delivered 289.8, 296.0 and 284.4 tok/s (median per-stream 95th-percentile update gap **31.6 ms** vs 33 ms previously). Starting from 50 °C GPU junction and 42.6 °C CPU, the 201-request run peaked at **84.0 °C** GPU junction, **69.6 °C** CPU and 1,091 RPM fan with zero swap growth, 0.313 s cooling over the first 50 requests (vs 0.948 s on `aa827b9`) and 0.464 s total cooling overall.

#### Live output comparison

The [earlier run on `aa827b9`](results/am4-aa827b9.json) and the [run on `e487731`](results/am4-e487731.json) used the same launcher settings. The comparison grouped the recorded SHA-256 digests by prompt and round, and by client within each burst.

| Requests | Identical reply digests |
| --- | ---: |
| Short, code, warmup and sanity | 20/20 |
| 4K and 16K prompts | 0/6 |
| Eight simultaneous clients | 5/8, 6/8 and 6/8, totaling 17/24 |

Both builds produced 512, 512 and 470 tokens on the short prompts. In the two rounds without cooling, generation rose from 140.7 and 145.0 tok/s to 149.6 and 156.4 tok/s.

Storing the router gates in their original BF16 representation (`89d48c7`) saved about 91 MiB. Free VRAM at `--hot 174` rose from 0.25 to 0.31 GiB before serving. The newer run retained 15 more permanent expert slots, with 4,550 versus 4,535 after 50 requests and 4,615 versus 4,600 after 201. CPU and GPU expert sums can round differently. The logs do not isolate the cause of each changed reply. Use the fixed-placement replay for kernel comparisons and treat the changed HTTP continuations as separate workloads.

#### Hardware findings and rejected decode experiments

Three AM4/RDNA3 hardware behaviors governed which optimizations won and which regressed:

* **Hybrid critical path:** On the 28 routed layers, work before recording the routed event (`combine`, `expand`, `short_route`) sits directly on the serial critical path delaying CPU AVX2 and SDMA start, while work after it (`layer.read`, GDP/MQA, `shared_ffn`) overlaps host compute and PCIe transfers. Moving reads ahead of `routed` hurts wall time even when it removes launches.
* **Uncached pinned host memory (`MTYPE_UC`):** Pinned host-mapped buffers (`descriptors`, `host_results`) bypass RDNA3 L2. Reading them from wide grids (192–3,500 workgroups) multiplies uncached PCIe traffic; only narrow grids (`transfer_tasks`, `combine_mapped`) should read pinned host memory once, while VRAM-only `combine_expand_direct` saves time when `plan.host` is empty.
* **Clang 21 HIP FP contraction:** Default `-ffp-contract=fast` can fuse `x - sum/128`, partner dot-product sums or `(half)fma(...)` into single-rounded `v_fma_mixlo_f16`, where a 1-ULP shift in `index_key` flips sparse top-2,048 selection. Use `#pragma clang fp contract(off)` with an `asm volatile("" : "+v"(y))` boundary when fusing FP32 norms with FP16 stores.

The following decode experiments were tested and rejected so they are not repeated:

| Rejected experiment | Measured impact / reason |
| --- | --- |
| Folding `column_sum` into `combine_mapped` | +446 µs target pass (L2 eviction) |
| 3-WG fused `write_streams` + `read_streams` | +87 µs target pass |
| Moving `read_pair` or `duo_wr_pair` ahead of `routed` | +138 to +143 µs target pass (delays host/SDMA overlap) |
| Split CPU `up`-first + direct PCIe sparse `down` | +895 µs target pass |
| 8 vs 6 CPU workers on single-stream 4K decode | 142.02 vs 142.52 tok/s |
| `v_perm_b32` in `columns.h` | 6.4 → 9.7 µs per kernel |
| `packed_row` (`gdp_lf`) vs `q8_rows` for GDP projections | 75.2 vs 70.6 µs |
| `Rows=1` Q8 kernels at `height == 3072` (`expand`, `gdp_out`, `shared_down`) | 3,072-wave occupancy stall (+13.0 / +13.5 / +25.7 µs) |
| Software-pipelined `head_pipe` | 963 vs 941 µs |
| `index_dec1..4` and 16-bank wave-coalesced `index_cached` | 10.42 vs 9.58 µs; 12.73 vs 11.41 µs (4K) / 20.61 vs 18.05 µs (16K) |
| `attend_fuse_*`, Q-hoisted `attend_four`, and `attend_two_reduce` at `n = 1` | Regressed (`+2.06 µs` at `n = 1`; kept `attend_*_reduce` for `count >= 2` only) |
| `delta_pair_norm` (6.46 µs) / `delta_one_norm` (6.35 µs) | Slower than `delta_short_norm` (5.92 µs) |
| Draft `fast_down` zero-skip branch and `fast_down2_combine` | 15.79 vs 13.18 µs; 17.20 vs 13.02 µs (`fast_down4_combine` won) |
| Column-transposing draft `down` weights | Rejected under precision rule (changes FP32 reduction tree) |
| Bypassing `transfer_tasks` to read pinned `descriptors` directly | +216 µs target pass (uncached `MTYPE_UC` PCIe reads across ~3,500 WGs) |
| Fusing `combine_mapped` into 192-WG `expand` over mapped host results | +687 µs target pass (192× uncached PCIe amplification; kept VRAM-only fusion) |
| `grouped_up` (`quads`/`triples`/`pairs` in `Plan::arrange` + 125-VGPR kernel) | +136 µs target pass and +158 ms CPU time (vs 92-VGPR `paired_up`) |
| Shared-weight 160-WG `twin_bf16_route_2..4` with `WavesPerTok = 2` | +57 µs target pass (2× longer serial election tail) |

#### Remaining single-stream decode bottlenecks

A post-optimization `MOEON_TRACE=1` breakdown of the 4K decode replay (`target = 12.75 ms`, `draft = 1.23 ms`) shows that single-stream decode is now bounded primarily by AM4 platform resources rather than launch overhead:

* **Host timeline (`12.75 ms`):** CPU AVX2 sparse experts take **5.98 ms** (47.5%, ~65 experts/step across 6 workers), `route_wait` takes **4.76 ms** (37.9%), `output_wait` takes **1.62 ms** (12.9%), and planning/submission is down to **0.22 ms** (1.8%).
* **GPU timeline:** `gdp_prepare` (**3.07 ms**, with `gdp1..4` at ~93.5% of RX 7900 XTX 900 GB/s peak VRAM bandwidth; `advance_filter` eliminated in `d323c7a`), `vector_experts` (**2.45 ms**), `shared_ffn` (**1.39 ms**), `MQA` (**1.08 ms**, further reduced in `d323c7a`/`e487731`), `wait_experts` (**1.07 ms** waiting on ~93 MB/step of PCIe SDMA H2D cold expert copies across ~28 pairs), and `output` (**0.99 ms**, `head1..3` at ~100% of VRAM bandwidth).

Reaching 160+ tok/s without relaxing precision will require changes beyond single-kernel RDNA3 micro-optimization—principally reducing per-step DDR4/PCIe cold expert work (while respecting exact placement rules), deeper host/GPU execution overlap across layer boundaries, or raising speculative acceptance per verification pass with a stronger draft architecture.

### Compare AM4 settings with fixed inputs

Use the same model paths, draft setting and local expert profile for both runs. These commands start a fresh process for each configuration. Run them one at a time with the server stopped.

```sh
sh examples/am4-xtx.sh bench --prompt 16360 --steps 64 --clients 1,2,8 > am4.json
MOEON_CPU_WORKERS=6 sh examples/am4-xtx.sh bench --prompt 16360 --steps 64 --clients 1,2,8 > six.json
```

The [model replay](../crates/moeon-bench/src/turn.rs) uses full logits and predetermined continuations. It shares the completed prompt pages across clients, reserves space for the largest client count plus a 160 MiB driver margin and reuses the expert cache between client counts. Keep their order fixed. HTTP requests also exercise scheduling, drafting, sampling and streaming.

| Report field | Interpretation |
| --- | --- |
| `cpu_workers`, `bulk_cpu_workers` | Actual worker limits, including the caller. |
| `prefill_cpu_rows`, `long_prefill_cpu_rows` | Configured CPU row limits per routed layer for batches through 4K and above 4K. |
| `usage.pcie` | Negotiated PCIe speed and lane count reported by Linux at the end of the phase. Unavailable readings are `null`. |
| `usage.process_cpu_s` | Total CPU seconds across process threads for this phase on Linux. Divide by the phase's wall seconds for average core use. |
| `usage.thermal_pause_s` | Time in deliberate cooling pauses during this phase. Throughput includes these pauses. |
| `usage.vram_experts`, `usage.workspace_experts` | Permanent and temporary expert slots at the end of the phase. |
| `traffic.expert_bytes` | Bytes of expert pairs sent to the GPU in this phase. Other PCIe traffic is excluded. |
| `traffic.cpu_jobs` | Rows computed on CPU. Multiple rows can share the same expert weights. |

Use `prefill` and each entry of `decode` for the phase results. For live serving, `/stats` exposes the same worker and row limits and cumulative `expert_bytes` and `process_cpu_s` counters. Subtract two readings to measure an interval. The server reads its CPU clock when a client requests stats.

Check the link under load when comparing AM4 boards. For a test without model weights, run `cargo run --release --locked --example bandwidth` and look for the link reading after the host-to-device copies. The copy timings report measured GB/s. Linux reports signaling speed in GT/s per lane and may reduce that speed at idle.

The X570 test machine reported 16.0 GT/s per lane and 16 lanes after each phase of a 4,096-token replay. The synthetic copy test on this host measured 26.1 GB/s in two-plane transfers (one expert pair) and 28.0 GB/s in 64-plane transfers. Real inference also reads weights on the CPU.

In the first run with the 16,360-token prompt and 64 forced steps above, CPU assistance stopped at 4K. The AM4 launcher selected six and eight workers. Prefill transferred 7,977 pairs (24.83 GiB) and took 3.65 s including 66 ms of cooling. One, two and eight clients retained the same 4,740 permanent slots and 538 temporary slots. This test exercises a partial page at the end of the prompt and a new page after 24 steps. A separate 4,096-token replay restricted to CPU IDs `0-3,8-11` selected four workers for both pools and also completed all three client counts.

A separate check of `/stats` used a warmup and four standalone eight-client bursts. The counter matched the transfer sum from all five phases (206.23 GiB). The bursts reached a median 297.2 tok/s. All 32 streamed outputs matched the [earlier eight-worker run](#eight-http-clients-with-and-without-a-loan) at 295.1 tok/s. Neither run included long prompts.

### Choosing the number of workers

The replay of [two eight-stream bursts](#lending-draft-memory-to-the-target) used 4,550 permanent and 1,050 temporary slots during decode. Each burst used 42 prompt tokens and 112 forced tokens per stream. Two eight-worker controls bracketed the six-worker test. The totals cover one pair of bursts, averaging the controls. Both configurations copied 27,265 expert pairs. All 1,792 compact score rows matched.

| Fixed pool size | Throughput including prefill | Process CPU time during decode | Cooling |
| ---: | ---: | ---: | ---: |
| 8 | 301.5 tok/s | 29.86 s | 32.4 ms |
| 6 | 303.3 tok/s | 24.11 s | 4.5 ms |

The single-stream test replayed [404 forced tokens](#timing-the-same-404-token-continuation) twice at each worker count, starting with 4,648 permanent slots. Generation at 4K averaged 138.0 tok/s with eight workers and 138.1 with six. Active 4K prefill took 946 and 991 ms respectively. This is why the extra helpers participate in large groups. The single-chunk 16K prompt ran entirely on the GPU in that build. All prompt logits and verification fields matched at both lengths.

### Loading expert banks on AM4

The loader on `87bbc50` packs disjoint ranges of each sparse expert bank while the engine thread pins the next bank. It leaves one worker for the engine and uses at most four helpers. Each helper finishes before the loader releases the source tensors. Quiet mode, unpacked weights and configurations with zero or one CPU worker keep the serial path.

Each release build started a fresh server on the 5700X and 7900 XTX using the AM4 launcher, Q8_0 draft and the same expert profile. The parallel build ran first. The startup test polled `/health` every 100 ms with the OS page cache intact. These are single starts with cached model data. Disk speed can change the result on a cold machine.

| Release build | Load 40 blocks | Launch to healthy | Peak CPU | Peak GPU junction |
| --- | ---: | ---: | ---: | ---: |
| Serial, `5deb31f` | 53.7 s | 55.55 s | 60.0 °C | 81 °C |
| Parallel, `87bbc50` | 30.1 s | 32.85 s | 59.4 °C | 80 °C |

Time to readiness fell by 22.7 s (41%). Peaks include one warmup, a short request and the 4K and 16K prompts. All four response hashes and expert traffic counters matched. Neither run grew swap.

In a separate [404-token replay](#timing-the-same-404-token-continuation) with 4,648 permanent slots, block loading took 53.5 and 29.1 s. All 262,144 prompt logits and 34,386 compact verification fields matched bit for bit. Both runs copied 5,767 expert pairs and used 12,847 CPU rows in generation. Active decode was 141.3 and 140.6 tok/s respectively. The saving comes at startup.

### Narrow Q8 projections during prefill

The [packed Q8 kernels](../crates/moeon-hip/kernels/packed.h) share a weight packet across 12 tokens. One wave computes three adjacent GDP outputs (24 or 72 in all) or four MQA outputs (128 or 256 in all). The lane mapping, FP32 accumulation order and output stride stay the same. In a sweep from 96 to 16,360 tokens the 24-output projection took 19% longer at 320 tokens and 19% less time at 1,024. The [dispatcher](../crates/moeon-core/src/engine.rs) keeps the previous kernels below 1,024 rows.

Both timings come from one instrumented build on the AM4 host with NemoChonk MXFP4_MOE and the Q8_0 draft loaded. Each pass started from the same expert profile with 4,648 permanent slots, a 16,384-row batch limit, six to eight CPU workers and a budget of 384 CPU rows per routed layer. A paced warmup confirmed fan rotation before each timed pass. Wall times include cooling during the prompt.

| Prompt tokens | Previous runs (ms) | 12-token runs (ms) | Mean time saved |
| ---: | ---: | ---: | ---: |
| 4,096 | 858.1, 862.7 | 852.0, 852.4 | 8.2 ms |
| 16,360 | 3,385.5, 3,390.2 | 3,363.4, 3,369.7 | 21.3 ms |

The previous kernels ran first and last at 4K. The order reversed at 16K. All 262,144 final scores matched bit for bit at each length. Expert copies and CPU rows also matched. Peak GPU junction was 82 °C and peak CPU temperature was 65.1 °C. Swap usage stayed flat. The [tiles example](../examples/tiles.rs) checks every output against the scalar reference at 1,024, 1,032 and 1,033 tokens, including the unused tail of the last tile.

### Sharing residual reads during prefill

When a batch has at least 2,048 rows and uses the feed-forward panels, two [stream kernels](../crates/moeon-hip/kernels/streams.h) reduce memory traffic within a layer.

* The router and attention normalize different combinations of the same three residual streams. `read_pair` reads each value once and keeps two independent FP32 sums. The router uses the attention output buffer until its shrink projection finishes.
* `write_ffn_panel` updates all three streams in FP32 and normalizes the new values while they are still in registers. It stores half-precision fragments directly in the layout consumed by the feed-forward projection, including the zero padding needed for a partial tile.

The benchmark compared these kernels against the separate passes on `e1be41b` with profiling off, using the [same AM4 settings and warmup](#narrow-q8-projections-during-prefill). Each result averages two runs. Shared reads ran first and last at 4K. The order reversed at 16K.

| Prompt tokens | Separate (ms) | Shared (ms) | Separate excluding cooling (ms) | Shared excluding cooling (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 840.0 | 826.7 | 840.0 | 826.7 |
| 16,360 | 3,369.0 | 3,327.3 | 3,335.4 | 3,278.7 |

All 262,144 final scores, expert transfers and CPU row counts matched at each length. The GPU junction peaked at 85 °C and the CPU at 66.1 °C with no swap growth. The [streams example](../examples/streams.rs) also checks both normalized inputs, the updated residuals and every bit of the packed input at 2,048, 2,064 and 2,065 rows.

Separate release checks matched the saved GPU-only and mixed CPU/GPU references across 29,884,416 logits and 300 draft proposals. With a 16,384-row batch limit the [workspace test](../examples/workspace.rs) matched all 196 evaluations with and without 538 temporary slots, including interrupted prompts and eight simultaneous sessions.

Reading the next layer's inputs while writing the current layer's results took 3,301.6 ms of active compute at 16K, compared with 3,301.5 ms for the simpler approach in the same profiling run. Keeping the work inside a single layer lets an interrupted prompt resume with just its residuals. On the fixed 404-token decode, variants that combined short stream operations took 13.65–13.73 ms per target pass against 13.60 ms for the control. Short batches keep the separate passes.

### Sharing MXFP4 packets across expert groups

When two adjacent 64-row groups use the same expert within one stripe, the [up projection](../crates/moeon-hip/kernels/expert_tiles.h) can decode each MXFP4 packet once for 128 rows. Each workgroup handles half the output features of both groups. The two output panels keep their usual layout. Unpaired groups use up to four 16-row tiles, including a three-tile path for 33–48 rows. This kernel runs on the column-packed path. The short decode kernels, cache placement and scratch size stay the same.

A single build switched between the previous up kernel from `a82cab0` and the paired kernel with profiling off on the [same AM4 setup](#narrow-q8-projections-during-prefill). The previous kernel ran first and last at 4K. The order reversed at 16K. Each cell averages two prompt passes.

| Prompt tokens | Previous (ms) | Paired (ms) | Previous excluding cooling (ms) | Paired excluding cooling (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 820.6 | 814.1 | 820.6 | 814.1 |
| 16,360 | 3,267.4 | 3,215.4 | 3,262.6 | 3,215.4 |

All 262,144 final scores matched bit for bit at each length. At 4K each pass copied 3,779 pairs and used 10,301 CPU rows. At 16K the counts were 5,426 and 10,188. The GPU junction peaked at 83 °C and the CPU at 65.8 °C with no swap growth. The [wide panel check](../examples/wide.rs) compared all 262,766,592 intermediate half-precision values across ten shapes, including odd stripe boundaries and adjacent groups from different experts. A separate mixed CPU/GPU release run matched all 16,777,216 saved logits, 168 draft proposals and the recorded expert traffic.

The [column-packed down projection](../crates/moeon-hip/kernels/columns.h) can also share weights across the same groups. Four waves normally cover 128 outputs for up to 64 input rows. When processing two full groups, each workgroup takes 64 outputs for all 128 rows. Both read the original intermediate layout.

This test compared the down kernel from `99c1a1b` with the paired version. Both used the same up kernel and the same stripe checks. The timed down kernels matched the compiled instructions in their respective release builds. Each cell averages two unprofiled runs, with the paired kernel first and last at 4K and the previous kernel first and last at 16K.

| Prompt tokens | Previous (ms) | Paired (ms) | Previous excluding cooling (ms) | Paired excluding cooling (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 820.0 | 818.7 | 820.0 | 818.7 |
| 16,360 | 3,249.9 | 3,220.8 | 3,242.8 | 3,214.1 |

The 4K difference was smaller than the spread between repeats. At 16K both paired passes finished faster, saving 28.7 ms on average after subtracting cooling. Every final score, transfer count and CPU row count matched. The GPU junction peaked at 83 °C and the CPU at 66.3 °C with no swap growth. The [column test](../crates/moeon-core/examples/columns.rs) matched all 2,528 output rows across 71 groups, including different experts side by side and an unpaired final group. The mixed CPU/GPU release run matched all 16,777,216 reference logits, 168 draft proposals and expert traffic.

### Packing attention queries during prefill

The [attention kernels](../crates/moeon-hip/kernels/mqa_tiles.h) convert each query to half precision once and lay out its 16 heads together for matrix instructions. Each wave reuses those values for two 16-key tiles. The packed queries temporarily occupy half of the output stripe. The value sum overwrites them after softmax, so the change needs no additional VRAM.

The [dispatcher](../crates/moeon-core/src/engine.rs) keeps the original path when the stripe length times the maximum attention window is below 32,768. With no earlier history, packing and scoring 128 queries took 18.6 µs against 14.9 µs originally. At 192 queries it took 24.9 µs against 32.6 µs. With 2,048 earlier positions even a 17-query stripe benefited, taking 17.6 µs against 24.2 µs.

Both paths ran in one build with profiling off on the [same AM4 setup](#narrow-q8-projections-during-prefill). The original path ran first and last at 4K. The packed path ran first and last at 16K. No cooling pauses occurred inside the timed passes.

| Prompt tokens | Original runs (ms) | Packed runs (ms) | Mean time saved |
| ---: | ---: | ---: | ---: |
| 4,096 | 811.5, 810.3 | 804.1, 800.8 | 8.5 ms (1.1%) |
| 16,360 | 3,202.7, 3,192.1 | 3,138.7, 3,140.0 | 58.1 ms (1.8%) |

All 262,144 final scores per pass matched bit for bit, including against the saved runs from before the expert changes. Transfer and CPU row counts stayed the same. Peak temperatures were 83 °C at the GPU junction and 65.9 °C on the CPU, with no swap growth. The [attention check](../examples/attention.rs) compared all scores before softmax, including final tile padding, and every output against the previous matrix path across eight shapes. Separate mixed CPU/GPU and GPU-only release runs matched all 29,884,416 reference logits, 300 draft proposals and recorded expert traffic.

In a separate experiment, a tile covering 64 input rows and 32 outputs sped up some isolated Q8 matrix projections. In the complete 16K pass, none of five variants improved active prefill time. The tile sizes stayed the same.

### Scoring eight experts per wave

For at least 256 prompt tokens, the [router](../crates/moeon-hip/kernels/routing.h) uses one wave to score eight experts across twelve tokens. Each lane loads two groups of four weights and three groups of four inputs per hidden column. Four consecutive iterations share the loop overhead. The FP32 accumulation order, wave reduction and tie breaking stay the same.

In a profiled 16K pass, routing took 124.3 ms against 147.3 ms for the previous four-expert, sixteen-token wave. Reducing the workgroup from eight waves to four gave a similar 124.5 ms. The workgroup stayed at eight waves. The same run tested a recurrent kernel that handled the final partial window separately and specialized checkpoint handling. This saved only 2.5 ms across all the recurrent layers and left total compute time within the spread of the controls. Moeon kept the original recurrent kernel.

A separate test measured the router change alone with profiling off on the [same AM4 setup](#narrow-q8-projections-during-prefill). The new router ran first and last at 4K. The previous router ran first and last at 16K. Each cell averages two runs.

| Prompt tokens | Previous (ms) | New (ms) | Previous excluding cooling (ms) | New excluding cooling (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 816.1 | 800.5 | 807.0 | 800.5 |
| 16,360 | 3,161.1 | 3,132.0 | 3,151.4 | 3,127.0 |

The 4K control spent an average 9.1 ms cooling, accounting for over half the 15.6 ms wall-time difference. All 262,144 final scores per pass matched the previous saved scores bit for bit. Pair copies and CPU traffic were unchanged. The GPU junction peaked at 83 °C and the CPU at 66.3 °C with no swap growth.

The [router example](../examples/router.rs) compared all 13,144,064 scores against the FP32 matrix reference across 23 sizes, including one token either side of a twelve-token boundary. All bits matched. Both timed kernels had the same compiled instructions as their respective release builds.

### Two short-batch experiments on AM4

Two tests on the same 404-token continuation left the decode kernels and cache policy unchanged. Each run restored the local expert profile and replayed the same 193 verification groups. Rates below exclude cooling and prompt processing.

* Changing the number of outputs and loads per wave in the shared Q8 feed-forward projections increased mean target time from 13.549 to 13.614 ms over three runs each. All saved score fields matched.
* While the GPU scored the vocabulary, the engine copied up to five high-scoring experts from the most recent CPU work into the GPU cache. CPU work fell from 12,847 to 12,146 rows, but copies rose from 5,767 to 6,372 pairs. The trial reached 141.0 tok/s against 140.7 and 140.8 for the surrounding controls. Raising the cap to eight used 6,785 copies for 141.0 tok/s. All 521 winning text tokens matched at both caps. The extra PCIe traffic bought little speed.

### Weighting cache slots by layer misses

One experiment gave more permanent cache slots to layers with many misses. For each layer, the allocator multiplied the expert profile counts by the fraction of routes outside that layer's top 169 experts, then ranked all experts together. This kept the initial budget at 4,732 pairs. On seven fixed continuations with one, two or eight streams, target time per step fell by 1.9% on average. For the 4K prompt, transfers during generation fell from 5,706 to 5,337 pairs. The target saved 40 ms on those 193 steps, but prefill took 28 ms longer.

Changing the placement also changes which experts run on the CPU. The top text token differed at 27 of 4,550 scored positions. Adding one eighth of each layer's total count to its uncached count before weighting reduced the mean speedup to about 1% and still changed 25 choices. Moeon retained the original allocation.

### Rejected AM4 experiments

Moeon dropped three optional settings under the [precision rule](../README.md#accuracy-first). The AM4 launcher keeps its original settings. The linked measurements document the trials and are excluded from the current performance figures.

| Trial | Target choices changed in 3,015 fixed positions | What ruled it out |
| --- | ---: | --- |
| [Separate thresholds for starting and continuing drafts](results/am4-adaptive.json) | 1 | At the disagreement the winning token led by 0.00208 in the standard run. Its competitor led by 0.00195 in the trial. |
| [Recent tokens in the draft vocabulary](results/am4-recent.json) | 0 | All six long live replies differed. Checking only the top token on the fixed replay missed that change. |
| [Weighting expert placement by expected misses](results/am4-pressure.json) | 10 | Reversing the run order reproduced all ten changes. All six long live replies differed. |

Changing verification groups or expert placement can move computation between CPU and GPU and affect rounding. Even when all tool and rewrite tests pass, compare the complete scores and the generated replies.

### First AM4 profile comparison

The AM4 launcher selected six workers for small jobs and eight for groups of 24 or more on the Ryzen 7 5700X. The [previous run](#eight-http-clients-with-and-without-a-loan) used eight workers throughout. The [attention selection](#keeping-attention-scores-in-registers) algorithm also changed between runs. Both used the same batch, expert budget, draft head, local expert profile and 84 °C junction target. The medians include cooling.

| Three rounds over HTTP | Eight fixed workers at `7ec0783` | AM4 profile |
| --- | ---: | ---: |
| 4K prefill, tok/s | 4,203 | 4,263 |
| 4K first token | 0.999 s | 0.986 s |
| 4K generation, tok/s | 142.2 | 141.4 |
| 16K prefill, tok/s | 4,496 | 4,478 |
| 16K first token | 3.666 s | 3.681 s |
| 16K generation, tok/s | 134.8 | 134.4 |
| Eight clients after long prompts, tok/s | 250.3 | 248.1 |

All six solo responses and 24 concurrent responses matched. The first burst took 4.77 s including 930 ms of cooling with the AM4 profile, compared with 4.09 s including 285 ms before. The next two bursts reached 250.7 and 248.1 tok/s. Lower CPU time in the controlled replay did not yield a clear throughput win under sustained load. Both runs peaked at 86 °C junction and 69.5 °C CPU with no swap growth. The AM4 run started at 51 °C junction and 54.8 °C CPU.

## HTTP and agent results on aa827b9

The [AM4 results](results/am4-aa827b9.json) cover 201 requests on the 5700X and 7900 XTX. This run repeated the [previous HTTP suite](#http-and-agent-results-on-1a92b98) with the same model, expert profile, Q8_0 draft, joint confidence thresholds, 16,384-token batch limit, `--hot 174` and 84 °C GPU junction target. The CPU now pauses at 85 °C and resumes below 84 °C. A separate supervisor stops the test at 88 °C CPU or 89 °C on any GPU sensor.

The table gives medians over three rounds including cooling. [Earlier Pyroclast runs](#comparing-the-previous-engine) used different settings and generated different text.

| Measurement | `1a92b98` | `aa827b9` | Earlier Pyroclast |
| --- | ---: | ---: | ---: |
| 4K prefill, tok/s | 4,781 | 5,013 | 4,381 |
| 4K first token | 0.884 s | 0.845 s | 0.963 s |
| 4K generation, tok/s | 139.6 | 138.8 | 157.4 |
| 16K prefill, tok/s | 4,854 | 5,035 | 4,961 |
| 16K first token | 3.398 s | 3.279 s | 3.327 s |
| 16K generation, tok/s | 136.5 | 135.0 | 155.5 |
| Eight clients combined, tok/s | 288.4 | 288.8 | 282.7 |

Prefill improved by 4.8% at 4K and 3.7% at 16K. Generation fell by 0.8 and 1.5 tok/s respectively. Neither moeon build reached its CPU pause threshold. The newer run started with a warmer GPU junction (56 °C versus 44 °C). All 26 sequential and 24 concurrent response hashes matched `1a92b98`.

Eight clients generated 128 tokens each in three bursts with four seconds between bursts. Combined rates were 288.8, 299.4 and 287.7 tok/s, including prompts and 0.013 s of total cooling. The last stream started in a median 301 ms. The median of the 24 streams’ 95th-percentile update gaps was 33 ms. The engine copied 50,945 expert pairs and processed 68,461 CPU expert rows, the same totals as before.

All 12 correctness checks, 126 workflow turns, 18 exact rewrites and live Pi and Hermes calls passed. The one-, two- and four-agent medians were 1.21, 1.98 and 2.79 s. The CPU peaked at 72.25 °C, the GPU junction at 86 °C and the GPU fan at 1,002 RPM. Swap usage did not grow.

## Short cooling checks on ac3b408

The [AM4 profile](#am4-profile) now pauses at 85 °C CPU and resumes below 84 °C. Two fresh servers repeated the start of the [earlier ten-minute workload](#ten-minutes-with-eight-clients-on-1a92b98) with the same model, draft, expert profile and 84 °C GPU junction target. The [measurements](results/am4-ac3b408.json) include prompts, cooling and completion of the final eight-client burst. Both runs restored zero cached tokens and had zero swap growth.

| Time limit | Requests | Output tokens | Wall time | Combined tok/s | Cooling | Peak CPU | Peak GPU junction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 min | 272 | 33,464 | 122.77 s | 272.6 | 0 ms | 72.9 °C | 79 °C |
| 3 min | 400 | 49,224 | 180.62 s | 272.5 | 51 ms | 77.5 °C | 84 °C |

All responses matched the corresponding hashes, token counts and finish reasons from `1a92b98`. The two runs began serving at 53.4 °C and 59.4 °C CPU respectively. Neither reached the CPU pause threshold. The CPU was still warming at the end of the longer run, so these checks do not establish ten-minute throughput.

The three-minute test also recorded readings from the motherboard's NCT6798 fan controller throughout the run. Comparing the first and last 30 seconds, median CPU Tctl rose from 69.6 to 76.9 °C. The [temperature input selected by the fan controller](https://docs.kernel.org/hwmon/nct6775.html) rose from 58.0 to 65.5 °C. Median fan speeds changed from 623 to 620 RPM on channel 1, 618 to 758 on channel 2 and 867 to 951 on channel 3. Linux did not label the physical headers. All three channels reported rotation throughout. The test left the fan curves unchanged.

To reproduce either run, use a fresh server and the [timed replay](#repeatable-http-measurements) with `--duration-s 120` or `--duration-s 180` and run ID `70639210`.

## HTTP and agent results on 1a92b98

The [AM4 run with a 75 °C CPU target](results/am4-1a92b98.json) repeated the [previous HTTP suite](#http-and-agent-results-on-8906ec9) on the same host. Both runs used the same model, draft, expert histogram, 16,384-token batch limit, `--hot 174`, 84 °C junction target, fan curve and power cap. The CPU resume threshold was 73 °C and the engine stop was 85 °C. An external supervisor covered the entire test, including model loading and shutdown. Its cutoffs were 78 °C CPU and 89 °C on any GPU sensor.

The table gives medians over three rounds with cooling included. The [historical Pyroclast results](#comparing-the-previous-engine) used different settings and generated different text.

| Measurement | `8906ec9` | `1a92b98` | Earlier Pyroclast |
| --- | ---: | ---: | ---: |
| 4K prefill, tok/s | 4,756 | 4,781 | 4,381 |
| 4K first token | 0.888 s | 0.884 s | 0.963 s |
| 4K generation, tok/s | 138.2 | 139.6 | 157.4 |
| 16K prefill, tok/s | 4,635 | 4,854 | 4,961 |
| 16K first token | 3.558 s | 3.398 s | 3.327 s |
| 16K generation, tok/s | 127.2 | 136.5 | 155.5 |
| Eight clients combined, tok/s | 154.8 | 288.4 | 282.7 |

Eight clients generated 128 tokens each in three bursts with four seconds of idle time between bursts. Combined throughput was 287.8, 300.8 and 288.4 tok/s. Total cooling fell from 8.782 s to 0.047 s. The last stream started in a median 305 ms, previously 300 ms. The median of the 24 streams’ 95th-percentile gaps between updates fell from 347 to 32 ms. All 26 sequential and 24 concurrent response hashes matched the previous run. Both runs processed 68,461 CPU expert rows and copied 50,945 expert pairs during these bursts.

The machine started cooler this time. The CPU started at 49.25 °C and the junction at 44 °C, compared with 55.25 and 52 °C previously. The CPU stayed below the old 69.5 °C threshold throughout. This comparison shows what the engine delivered with little cooling time. It cannot isolate the effect of raising the CPU target.

All 12 correctness checks, 126 workflow turns, 18 exact rewrites and live Pi and Hermes calls passed. The one-, two- and four-agent medians were 1.21, 1.96 and 2.78 s. Across all 201 requests the CPU peaked at 67 °C, GPU junction at 82 °C and GPU fan at 952 RPM. Swap usage did not grow.

### Ten minutes with eight clients on 1a92b98

The [timed HTTP replay](#repeatable-http-measurements) ran on a fresh server with eight clients, a 128-token cap and no idle time between bursts. This used different prompts from the three-round test. Each burst used a new marker and restored zero cached tokens. This run used the original 75 °C pause and 73 °C resume thresholds.

The [full measurement](results/am4-1a92b98-sustained.json) covered 680 requests in 85 bursts. The server generated 84,128 tokens in 607.14 seconds, including the final burst, for **138.6 tok/s combined**. Cooling took 296.43 s (48.8% of elapsed time). The counter combines CPU and GPU pauses. Subtracting these pauses gives 270.8 tok/s, a diagnostic rate that excludes time the clients spent waiting.

Each interval ends at the completed burst closest to the minute boundary. Throughput includes initial prompts, cooling and time between requests.

| Minute | Generated tokens | Combined tok/s | Cooling, seconds | Peak CPU, °C | Median GPU fan, RPM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16,072 | 264.9 | 2.29 | 74.1 | 1,492 |
| 2 | 11,664 | 200.2 | 15.21 | 75.0 | 986 |
| 3 | 8,696 | 135.7 | 31.11 | 75.0 | 746 |
| 4 | 6,960 | 130.3 | 27.56 | 75.0 | 746 |
| 5 | 7,880 | 125.2 | 33.90 | 75.0 | 746 |
| 6 | 7,064 | 114.2 | 35.70 | 75.0 | 747 |
| 7 | 6,040 | 103.9 | 35.86 | 75.0 | 746 |
| 8 | 6,144 | 107.3 | 34.92 | 75.0 | 746 |
| 9 | 6,752 | 101.9 | 41.06 | 75.0 | 746 |
| 10 | 6,856 | 106.7 | 38.83 | 75.0 | 746 |

The supervisor saw a peak CPU temperature of 75 °C, a peak GPU junction temperature of 86 °C and zero swap growth. The GPU fan ran at a median 746 RPM and peaked at 1,547 RPM. Sound levels and CPU fan tachometer readings were unavailable.

### Narrowing the CPU cooling gap

After the timed run, the resume threshold rose from 73 to 74 °C. The pause threshold stayed at 75 °C. Both versions of the [temperature monitor](../crates/moeon-core/src/thermal.rs) evaluated the same 5,895 recorded samples using the short-batch thresholds. They agreed on every decision to start a pause. At 3,143 samples the CPU was at least 73 °C and below 74 °C, and the GPU met its resume conditions. In those samples the new setting would allow a paused engine to resume earlier. The readings include times when the engine was already running, and resuming changes subsequent temperatures. This replay checks the thresholds only. Sustained throughput with the narrower gap remains unmeasured.

## HTTP and agent results on 8906ec9

The [three-round run](results/am4-8906ec9.json) used the same 5700X, 7900 XTX, Q8_0 MTP, local expert profile, 16,384-token batch limit, `--hot 174`, 84 °C junction target and four-second gaps as the [previous AM4 run](#http-and-agent-results-on-5e27dd6). The new run started at 52 °C junction and 55.25 °C CPU. It includes the [cache update for busy sessions](#expert-placement-with-six-to-eight-clients), smaller transfers, AVX2 changes and [four-wave projection](#four-waves-for-column-packed-experts). Medians include cooling. The [Pyroclast 0.6.21 results](#comparing-the-previous-engine) came from earlier runs on the same host with different settings and generated text.

| Measurement | `5e27dd6` | `8906ec9` | Earlier Pyroclast |
| --- | ---: | ---: | ---: |
| 4K prefill, tok/s | 4,731 | 4,756 | 4,381 |
| 4K first token | 0.893 s | 0.888 s | 0.963 s |
| 4K generation, tok/s | 136.3 | 138.2 | 157.4 |
| 16K prefill, tok/s | 4,741 | 4,635 | 4,961 |
| 16K first token | 3.478 s | 3.558 s | 3.327 s |
| 16K generation, tok/s | 132.9 | 127.2 | 155.5 |
| Eight clients combined, tok/s | 265.0 | 154.8 | 282.7 |

4K prefill rose 0.5% and generation rose 1.4%. At 16K, prefill fell 2.2% and generation fell 4.3%. All six 4K and 16K replies matched the earlier hashes. The three 16K requests took 22.34 s in total, up from 21.36 s. Recorded cooling increased from 0.16 to 1.44 s. Excluding those pauses, the same requests took 20.90 s, down from 21.20 s. The pause counter covers the full request, so it cannot isolate cooling during prefill.

The biggest slowdown came with eight concurrent requests. Throughput was 173.7, 154.8 and 147.4 tok/s, including the initial prompts. Each burst reached the 69.5 °C CPU pacing threshold. Recorded pauses were 2.31, 3.14 and 3.34 s. The three bursts spent a total of 8.78 s cooling, up from 0.61 s. Their median throughput excluding pauses rose from 279.7 to 285.4 tok/s. The last stream started in a median 300 ms in both runs. Across the 24 streams, the median 95th-percentile gap between updates grew from 36 to 347 ms.

Across those bursts the CPU handled 68,461 expert rows, down from 73,461, and the GPU received 50,945 expert pairs, down from 54,874. All 26 sequential response hashes matched, including warmups and checks. Of the 24 concurrent responses, 18 matched. The changed cache policy can alter CPU placement and rounding during concurrent requests. Differences in starting temperatures, cooling and replies limit what can be inferred from a single pair of runs.

All 12 correctness checks, 126 workflow turns, 18 exact file rewrites and live Pi and Hermes checks passed. One, two and four agents completed six turns each in median wall times of 1.22, 1.96 and 3.59 s. Each four-agent run included 0.76–0.80 s of cooling. Across all 201 requests the GPU junction peaked at 87 °C, the CPU reached 71.75 °C and swap use did not grow.

### Public HTTP replay on 8906ec9

The [public replay](#repeatable-http-measurements) ran twice per server with run ID `70639210`, eight clients, a 128-token cap and four seconds between cases. Both `0413e57` and `8906ec9` used the faster cache adaptation. The [results](results/am4-8906ec9.json) include totals under `public_replay`. Each server handled ten measurements covering 24 streamed responses. All response hashes, CPU job counts and expert transfers matched. Each server transferred 230.1 GiB of expert weights.

| Two eight-client bursts | `0413e57` | `8906ec9` |
| --- | ---: | ---: |
| Generated tokens | 2,048 | 2,048 |
| Wall time including prefill | 7.518 s | 8.611 s |
| Recorded cooling | 0 s | 1.148 s |
| Combined throughput | 272.4 tok/s | 237.8 tok/s |
| Throughput excluding cooling | 272.4 tok/s | 274.4 tok/s |
| Process CPU time per token | 18.48 ms | 18.33 ms |
| Mean time until the last stream started | 323 ms | 321 ms |

The new run reached the 69.5 °C CPU pacing threshold during both bursts. The earlier CPU peak was 68.25 °C. With cooling included the new run was 12.7% slower. Across all ten measurements, process CPU time fell from 80.50 to 79.29 s and wall time rose from 23.20 to 24.13 s. On single requests, wall time including generation fell 1.4% at 4K and 0.6% at 16K. These synthetic prompts differ from those in the three-round suite.

After the replay, `python3 tools/compare.py --rounds 2 --tokens 128` checked six cached prompts with and without speculation. All 24 responses matched their case's reference after removing generated tool call IDs. This included a seeded sample, a tool call and a stop string.

A repeat of the public replay ran on a fresh server with `MOEON_CPU_WORKERS=4` for both small and bulk jobs. All 24 responses still matched. CPU time across the ten measurements fell from 79.29 to 59.59 s. The two eight-client bursts still reached 69.5 °C on the CPU and spent 5.00 s cooling. Together they delivered 160.1 tok/s including cooling and 262.6 tok/s excluding it. The AM4 launcher keeps its six and eight worker limits. A lower worker count saved CPU time on this host but did not solve the cooling delays.

## Four waves for column-packed experts

The AVX2 workers and Radeon read the same [column layout](#sharing-sparse-expert-weights-between-the-cpu-and-gpu) for the MXFP4 down projection. In a prompt, the [GPU kernel](../crates/moeon-hip/kernels/columns.h) now uses four waves for 128 outputs at a time. Previously eight waves covered 256 outputs. Six workgroups still produce all 768 outputs for each token. Alternating between two tiles in shared memory lets each group transpose the next weights with a single barrier per 32 input channels. A group of 33–48 tokens uses three 16-token tiles, saving the fourth tile's matrix operations. The order of the products is unchanged.

The comparison used one instrumented engine with the AM4 workers, `--hot 166` and an 82 °C junction target. Each prompt ran through the original kernel, the new kernel and a variant that reads the exponents early, then through all three in reverse order. Each trial started with the same expert histogram. The means include two runs per variant. Active prefill excludes the engine's cooling pauses. The down projection column counts only time in the grouped GPU kernel.

| Prompt | Kernel | Down projection | Active prefill | Wall time | Process CPU time |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | Eight waves | 110.5 ms | 848.4 ms | 1,010.7 ms | 3.49 s |
| 4,096 | Four waves | 101.4 ms | 831.4 ms | 960.0 ms | 3.39 s |
| 4,096 | Four waves, early exponents | 101.7 ms | 835.2 ms | 946.3 ms | 3.39 s |
| 16,360 | Eight waves | 434.5 ms | 3,346.4 ms | 3,586.6 ms | 3.99 s |
| 16,360 | Four waves | 400.8 ms | 3,314.5 ms | 3,544.5 ms | 3.89 s |
| 16,360 | Four waves, early exponents | 401.6 ms | 3,321.1 ms | 3,556.0 ms | 3.89 s |

Moeon kept the simpler four-wave implementation. Active prefill fell 2.0% at 4K and 1.0% at 16K. Cooling varied between runs and accounted for about 34 ms of the 51 ms wall-time difference at 4K. Reading the exponents early had the best 4K wall time but took longer during active work at both sizes.

All 262,144 logits matched bit for bit within each prompt size. Every 4K pass copied 3,723 expert pairs and used 10,063 CPU expert rows. At 16K the counts were 4,733 and 9,574. The MXFP4 weights on the CPU, their transfer format and the short decode kernels are unchanged.

The compiled `column_prefill` instructions in the release binary matched the timed kernel byte for byte. On gfx1100 the compiler used 194 vector registers per thread, up from 149, with no reported spills. The [real-weight comparison](../crates/moeon-core/examples/columns.rs) against the original row layout now covers every group size from 1 to 64. All 2,080 output rows matched bit for bit. Run it with `cargo run -p moeon-core --release --locked --example columns` after setting `MOEON_MODEL`.

The release build passed the [checkpoint comparisons](#reading-short-cpu-expert-results-directly) again. All 13,107,200 GPU-only logits and 16,777,216 mixed CPU/GPU logits matched the previous references exactly. All 300 draft IDs and the mixed prefill traffic counts matched too.

## Reading short CPU expert results directly

For a batch of up to eight tokens with CPU experts, [the engine](../crates/moeon-core/src/engine/host.rs) sends the GPU one address per expert rank alongside the existing descriptors. Each address points to a result in GPU scratch space or a mapped CPU buffer. Short batches have no tile groups, so the addresses fit in the space reserved for those groups. The [GPU reduction](../crates/moeon-hip/kernels/streams.h) reads each result in the original rank order after the CPU workers finish. This saves one copy kernel per layer with CPU work. Longer batches still copy the packed CPU vectors into GPU scratch space first.

On the 5700X and 7900 XTX, the test replayed [404 forced tokens](#timing-the-same-404-token-continuation) after a 4K prompt at `--hot 166`. Two trials of each path gave 13.69 → 13.59 ms per target step and 139.4 → 140.3 tok/s including the draft. Loading the vectors before starting the sums gave similar results. The prompt logits and all 34,386 greedy score fields matched in all six trials.

The [eight-client workload](#keeping-avx2-sums-in-registers) delivered 309.0 → 311.9 tok/s including prompt processing and cooling. The total pauses were 188 and 117 ms respectively. Excluding them, the rates were 314.1 and 315.1 tok/s. All recorded scores matched across four bursts per path. Each path used 50,774 expert transfers and 69,396 CPU expert rows.

For each batch size `n` from one to eight, the [test](../crates/moeon-core/examples/combine.rs) covered every CPU job count from zero to `10 × n`. It shuffled the CPU destinations, left their GPU slots filled with NaNs and compared the direct reduction with the original copy and reduction. All 1,594,368 output values matched bit for bit across 368 cases. Run it on a supported GPU with `cargo run -p moeon-core --release --locked --example combine`. It needs no model weights.

The real-weight test included resumed checkpoints, packed sequences and prompts up to 16,384 tokens. With mixed placement, all 16,777,216 logits, 168 draft IDs and the CPU job and transfer counts matched `d0273fe`. The independent GPU-only replay matched the saved reference across 13,107,200 logits and 132 draft IDs.

## Keeping AVX2 sums in registers

The [AM4 expert loop](../crates/moeon-router/src/host.rs) accumulates even and odd MXFP4 blocks separately. In the previous single-input loop, the compiler placed both running sums on the stack and used a variable index on every block. Processing four blocks together lets the compiler keep both sums in vector registers on the 5700X. When two to four inputs share the same weights, the loop uses two blocks per iteration. The reduction order and AVX2, FMA and F16C requirements are unchanged. This applies to the up projection and the row-based down projection. Sparse down projections still skip inactive columns.

Run the [CPU benchmark](../crates/moeon-router/examples/host.rs) with the number of workers to test. The first command uses the original dense workload. The second packs the down projections by column and gives about 16% of the up rows positive activations. It reports time per expert without estimating bandwidth from skipped weights. Both runs compare the output bits for separate and grouped pairs.

```sh
MOEON_SPARSE_EXPERTS=0 cargo run -p moeon-router --release --locked --example host -- 6
MOEON_SPARSE_EXPERTS=1 cargo run -p moeon-router --release --locked --example host -- 6
```

The same benchmark linked against each router library with the release profile's ThinLTO and four code generation units. With six workers on the 5700X, these are medians of five runs per version in alternating order. The sparse fixture activated 31,792 of 196,608 rows. Times are microseconds per token per expert.

| Jobs per submission | Dense before | Dense after | Sparse before | Sparse after |
| --- | ---: | ---: | ---: | ---: |
| 1 | 100.32 | 92.31 | 84.69 | 80.72 |
| 4 | 89.42 | 84.28 | 77.09 | 73.25 |
| 8 | 88.12 | 82.71 | 75.94 | 71.20 |
| 24 | 86.36 | 83.73 | 72.97 | 68.65 |
| 24 grouped pairs | 53.50 | 49.75 | 50.25 | 48.40 |

Build settings matter here. A diagnostic linked without ThinLTO emitted a different loop and lost most of the single-input gain. With ThinLTO, the benchmark and server produced matching instruction sequences for all six row functions after normalizing addresses. This held for both versions.

In the full AM4 engine, the effect on throughput was small. Trials alternated between the two loops. Each started with the same weights and a fresh expert profile. The [404-token continuation](#timing-the-same-404-token-continuation) ran three times per loop with `--hot 166`. The eight-client workload used `--hot 174` and two trials per loop, each with two bursts of 42 prompt tokens and 112 forced continuations per lane. All recorded scores matched bit for bit within each workload.

| Workload | Process CPU ms per generated token, before → after | Wall tok/s, before → after |
| --- | ---: | ---: |
| Single client after 4K | 25.25 → 24.82 | 139.2 → 139.5 |
| Eight clients | 12.61 → 12.53 | 310.5 → 309.4 |

CPU time covers generation across all process threads. Eight-client throughput includes prompt processing and cooling. The eight-client trials paused for a total of 116 ms before and 172 ms after the change. Excluding those pauses the rates were 313.6 and 314.1 tok/s. The clearer gain was lower CPU use on a single stream.

A repeat of the eight-client workload restricted the 5700X to four cores and their siblings (`0-3,8-11`). The AM4 profile selected four workers. With the usual 56% CPU share for short busy batches, the two runs averaged 270.5 tok/s including cooling and 304.4 tok/s excluding it. Single runs at 42%, 48%, 54% and 58% reached 290.6, 299.1, 305.1 and 301.6 tok/s excluding cooling. At 42% the engine transferred 31,470 pairs across the two bursts, up from 25,387. The alternative shares changed two to five winning text tokens out of 1,792. The default stayed at 56%. A restricted 5700X still has its original memory system and caches.

## Batching small transfers during generation

The [target and draft](../crates/moeon-core/src/engine/tables.rs) each upload the active page addresses, sequence descriptors, row indices and token IDs together. The target includes the indices of rows that need logits. This replaces four or five small HIP copies per pass with one. If another request interrupts a prompt, the engine keeps the original bytes and restores the tables before resuming the next layer.

The GPU writes greedy results and draft predictions directly to the same 4,224-byte host mapping at different times. The inference thread waits for the compute stream before reading the completed rows. Sampling paths that need the full vocabulary still receive all 262,144 logits.

The test replayed the [same 404 tokens](#timing-the-same-404-token-continuation) after a 4,096-token prompt on the 5700X and 7900 XTX. Each run started after a cooldown and a reset of the local expert profile. The AM4 pool used six workers for small groups and eight for larger groups with `--hot 166` and a 16,384-row batch limit. Each variant ran twice in opposite orders. No run paused for cooling during generation.

| Transfer method | Target ms/step | Draft ms/step | Generated tok/s |
| --- | ---: | ---: | ---: |
| Separate copies | 13.76 | 1.42 | 137.9 |
| Combined upload | 13.69 | 1.38 | 138.9 |
| Combined upload and mapped draft output | 13.73 | 1.33 | 139.0 |
| Combined upload and both mapped outputs | 13.70 | 1.32 | 139.3 |

All eight runs returned identical bytes for the prompt logits and 34,386 greedy score fields. Each replay ran 12,847 CPU expert jobs and transferred 5,767 expert pairs. Draft prefixes matched 211 of 328 proposed tokens against the fixed continuation. The combined improvement was about 1%. The small difference between mapping one and both outputs is within the spread of the repeated measurements.

With the combined transfers in the release build, the GPU-only comparison matched 13,107,200 logits and 132 draft IDs. The mixed AM4 comparison matched 16,777,216 logits, 168 draft IDs and all expert traffic counts. [Verification](../examples/verify.rs) fills all 16 target rows and, with MTP loaded, all 64 draft entries. [The workspace check](../examples/workspace.rs) also exercises nested calls that overwrite the suspended prompt's tables at both batch limits.

## Expert placement with six to eight clients

With `MOEON_BUSY_CACHE=1`, [the cache](../crates/moeon-core/src/residency.rs) gives recent routes more weight in batches with at least six active sessions. The setting requires sparse experts and CPU workers. GPU-only requests and stable placement skip this policy. Its effect on which weights stay in VRAM can persist into later requests. Check `busy_cache` in `/stats`, the model benchmark or the HTTP replay's `usage` object.

During packed prefill of at least 64 rows, the policy quarters the existing scores, then adds a term proportional to each expert's share of the new tokens. It multiplies that fraction by 256 and caps the result at 64. The previous multiplier and cap were 32 and 16. During decode of up to eight rows, scores halve every 16 passes instead of every 32. The CPU share and total number of expert slots stay the same.

The benchmark timed two successive bursts using different sections of repository source files, a local profile and a fixed continuation for each client. The GPU held 4,550 permanent experts and [borrowed](#lending-draft-memory-to-the-target) 713 more during prefill and 1,050 during decode. Two controls bracketed the other policies. Each pair of bursts started from the same cache state. Throughput includes prefill and cooling. The CPU and transfer columns count the full request per generated token, including prefill.

| Clients | Prompt + generated tokens per client | Cache setting | Combined tok/s | CPU ms per token | Pairs copied per token |
| ---: | ---: | --- | ---: | ---: | ---: |
| 6 | 128 + 128 | Off | 250.9 | 18.62 | 17.60 |
| 6 | 128 + 128 | On | 257.9 | 17.76 | 16.71 |
| 8 | 42 + 112 | Off | 302.0 | 15.93 | 15.06 |
| 8 | 42 + 112 | On | 309.7 | 15.12 | 14.08 |

The six-client test ran each setting twice and the eight-client test ran the new setting once. Most of the gain came in the first burst. The second six-client burst took about the same time and transferred 1.7% more pairs. Moving work between the CPU and GPU changed the winning text token at 6 of 1,536 positions in the six-client replay and 5 of 1,792 with eight clients. All repeated runs with the same placement matched.

The [public HTTP replay](#repeatable-http-measurements) ran again on two fresh servers. Across both eight-client bursts, combined throughput rose from 268.1 to 272.4 tok/s. Neither server paused for cooling in those bursts. CPU time per generated token fell 2.5% and transferred pairs fell 3.1%. The last stream started in 321 ms on average before and 323 ms after the change. Response hashes matched for 15 of 16 concurrent replies and 7 of 8 solo replies. Set `MOEON_BUSY_CACHE=0` to keep the previous scoring policy in the AM4 launcher.

## CPU experts above 4K

The [planner](../crates/moeon-core/src/residency.rs) can send small groups of missing experts to the CPU during a 4,097–16,384-token batch. It uses the same [row cost and group limits](#sharing-prefill-across-the-5700x-and-7900-xtx) as at 4K and [copies only selected activations](#copying-only-the-activations-needed-on-the-cpu). At a 16K batch limit the host input buffer uses 48 MiB of pinned system memory, 36 MiB more than at 4K. The GPU allocation is unchanged.

Set `MOEON_LONG_PREFILL_CPU_ROWS` between 0 and 512. The limit requires CPU workers and sparse experts. Stable placement and requests that require GPU arithmetic bypass the planner. CPU and GPU reductions round differently, and small differences can change later expert choices and generated tokens. To reproduce the earlier placement above 4K, run

```sh
MOEON_LONG_PREFILL_CPU_ROWS=0 sh examples/am4-xtx.sh --port 8080
```

Each trial started with the local expert profile restored and used a prefix of the same 16,360-token input. The RX 7900 XTX held 4,648 permanent expert pairs (`--hot 166`) with an 82 °C junction target. The four-core tests restricted the 5700X to CPU IDs `0-3,8-11`. Each row shows the means of two GPU-only trials and two trials with a 384-row limit, including cooling. Each pair of GPU-only runs bracketed the mixed runs.

| Available cores | Input tokens | GPU-only wall time | With CPU assistance | Expert transfers before → after |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 4,097 | 1,204 ms | 983 ms | 6,717 → 3,733 |
| 4 | 8,192 | 1,995 ms | 1,739 ms | 7,397 → 4,613 |
| 4 | 12,288 | 2,794 ms | 2,542 ms | 7,663 → 5,067 |
| 4 | 16,360 | 3,736 ms | 3,562 ms | 7,950 → 5,426 |
| 8 | 16,360 | 3,701 ms | 3,554 ms | 7,950 → 5,426 |

With eight cores, the CPU ran 10,188 expert rows and saved 7.86 GiB of weight transfers. Time excluding cooling fell from 3,578 to 3,371 ms. Single trials at 448 and 512 rows took 3,354 and 3,359 ms excluding cooling. Moeon kept the 384-row limit used at 4K. In the four-core runs all 262,144 logits matched on repetition of the same placement at each length. At 8,192 tokens, changing placement changed the top prediction.

A separate transfer check copied every input row to the host without changing CPU placement. Across 11 cases with up to 16,384 tokens, packed conversations, restored checkpoints and continued generation, the two copy methods matched all 16,777,216 logits, 168 draft IDs and the CPU job and expert transfer counts. In a second suite with the long-prompt limit set to zero, all 17,301,504 logits, 168 draft IDs and job and transfer counts matched `aee5018`.

### HTTP and agent results on 5e27dd6

This run repeated the [previous HTTP suite](#http-and-agent-results-on-5c3044b) with [selective input transfers](#copying-only-the-activations-needed-on-the-cpu) and CPU help above 4K. The [three-round results](results/am4-long.json) used the same prompts, four-second intervals and 84 °C junction target. The junction and CPU started at 55 °C and 54.6 °C. All medians include cooling. The [earlier Pyroclast figures](#comparing-the-previous-engine) were measured separately with different server settings and replies.

| Measurement | `5c3044b` | `5e27dd6` | Earlier Pyroclast |
| --- | ---: | ---: | ---: |
| 4K prefill, tok/s | 4,576 | 4,731 | 4,381 |
| 4K first token | 0.922 s | 0.893 s | 0.963 s |
| 4K generation, tok/s | 136.4 | 136.3 | 157.4 |
| 16K prefill, tok/s | 4,501 | 4,741 | 4,961 |
| 16K first token | 3.662 s | 3.478 s | 3.327 s |
| 16K generation, tok/s | 133.3 | 132.9 | 155.5 |
| Eight clients combined, tok/s | 281.6 | 265.0 | 282.7 |

4K prefill rose 3.4% and 16K rose 5.3%. Eight clients reached 265.0, 269.6 and 259.6 tok/s. The bursts included 9, 316 and 283 ms of cooling respectively. Excluding recorded pauses, the median was 279.7 tok/s against 281.6 previously. The 44-token prompt reached the first token in a median 201 ms and generated 139.1 tok/s. The 1,058-token code case took 546 ms to return one token.

Of 26 sequential responses, 21 matched the earlier hashes. All three 16K responses and the two 4K responses after the first 16K request changed. Long prompts affect which experts stay resident, which can also change the CPU assignments of later requests. All three long replies identified the 1,165 records and their ID range correctly. Of 24 concurrent responses, 18 matched. Generation rates cover different continuations.

All 12 correctness checks, 126 workflow turns, 18 exact rewrites and live Pi and Hermes calls passed. One, two and four agents completed six turns each in median wall times of 1.23, 1.98 and 2.78 s. Across 201 requests the GPU junction reached 85 °C and the CPU reached 69.5 °C. Swap use did not grow.

## Copying only the activations needed on the CPU

Each input token has 768 FP32 activations for a routed layer. Copying all 4,096 tokens across 28 layers costs 336 MiB, even when only a few tokens need CPU experts. Starting at 1,024 rows, the [host planner](../crates/moeon-core/src/engine/host.rs) can read the routing decisions while the GPU projects those activations. It sorts and deduplicates the selected token indices, then the [copy kernel](../crates/moeon-hip/kernels/vector.h) writes each row to its original position in the host buffer. The CPU waits for the copy before reading it.

On the [same 4K replay](#keeping-the-gpu-busy-during-cpu-prefill) there were 10,301 CPU jobs. Even if every job needed a different input, the transfer would be at most 30.2 MiB. All six trials used the same 3,779 expert transfers and matched every one of the 262,144 logits. The three schedules ran in order, then in reverse. The means include different amounts of cooling, so the active times help isolate the effect of the change.

| Schedule | Wall time | Active time |
| --- | ---: | ---: |
| Copy all rows | 961.5 ms | 878.3 ms |
| Copy selected rows | 938.4 ms | 863.5 ms |
| Start planning during projection and copy selected rows | 941.7 ms | 852.6 ms |

Moeon kept the third schedule. Against `5c3044b`, the [packed input and checkpoint comparison](#keeping-the-gpu-busy-during-cpu-prefill) matched all 17,301,504 logits, 168 draft IDs and all CPU job and expert transfer counts.

## Keeping the GPU busy during CPU prefill

In [mixed prefill](../crates/moeon-core/src/engine.rs) the CPU reads a separate copy of the input and writes its results into mapped host memory. The GPU can run its expert groups while the CPU is still working. Previously the GPU worker waited for the CPU immediately after submitting attention and the shared feed-forward layer. It now queues the GPU expert groups too, waits for the CPU before merging the host rows, then combines all ranks in their original order.

The benchmark replayed the same 4,096 tokens on the Ryzen 7 5700X, restricting the process to both SMT threads of four, six or eight cores. This tests different core budgets on a single processor. Each run used `MOEON_CPU_WORKERS=am4`, `MOEON_PREFILL_CPU_ROWS=384`, `--batch 16384`, `--hot 166`, the local expert profile and an 82 °C junction target. Before each repeat, the benchmark restored the initial expert cache and let the CPU cool to 55 °C or less. Two controls bracketed two trials of the new schedule. The table shows means. Active time excludes cooling, and CPU seconds sum all threads.

| Available cores | Previous wall | New wall | Previous active | New active | Previous CPU | New CPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1,158 ms | 994 ms | 1,114 ms | 922 ms | 2.46 s | 2.56 s |
| 6 | 1,073 ms | 945 ms | 1,001 ms | 878 ms | 3.03 s | 3.07 s |
| 8 | 1,071 ms | 909 ms | 953 ms | 875 ms | 3.67 s | 3.63 s |

All twelve passes used 10,301 CPU rows and 3,779 transferred pairs. All 262,144 logits matched at each core budget. In separate trials, capping CPU work at 288 rows per layer on four cores took 890 ms active, and raising the limit to 512 on eight cores took 866 ms. Both changed expert placement and some scores. The default stayed at 384 rows. A single 16,360-token batch already uses GPU experts throughout.

The host starts this overlap at 1,024 rows. Below that point the cost of starting and joining a separate thread eats into the time saved. The eight-core test used prefixes of the same input, with two trials between two controls per length. Every logit matched at each length.

| Rows | Previous active | Overlapped active | Previous CPU | Overlapped CPU |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 317.4 ms | 317.8 ms | 2.02 s | 2.32 s |
| 512 | 374.4 ms | 367.0 ms | 2.35 s | 2.67 s |
| 1,058 | 481.7 ms | 470.7 ms | 2.67 s | 2.68 s |
| 2,048 | 609.1 ms | 582.6 ms | 3.17 s | 3.16 s |

A separate check compared the release build with `a3be64c` using 143 permanent slots per routed layer on average to leave room for multiple checkpoints. The 11 cases included 1,024, 2,048, 2,049, 4,095, 4,096 and 4,097 rows, packed conversations and continuations from both the original and restored states. The CPU job and transfer counts matched. All 17,301,504 logits and 168 draft IDs were identical.

### HTTP and agent results on 5c3044b

A repeat of [the full AM4 run](#http-and-agent-results-on-28a77f7) used [overlapped prefill](results/am4-overlap.json) with the same model, prompts, launch settings and four-second gaps. All 26 sequential output hashes and 24 concurrent hashes matched. The GPU junction and CPU started at 54 °C and 45.6 °C, compared with 55 °C and 52.4 °C previously. The following three-round medians include cooling. The [historical Pyroclast figures](#comparing-the-previous-engine) come from two saved runs with different server settings and replies.

| Measurement | Previous AM4 | Overlapped AM4 | Earlier Pyroclast |
| --- | ---: | ---: | ---: |
| 4K prefill, tok/s | 4,229 | 4,576 | 4,381 |
| 4K first token | 0.997 s | 0.922 s | 0.963 s |
| 4K generation, tok/s | 136.6 | 136.4 | 157.4 |
| 16K prefill, tok/s | 4,464 | 4,501 | 4,961 |
| 16K first token | 3.694 s | 3.662 s | 3.327 s |
| 16K generation, tok/s | 133.8 | 133.3 | 155.5 |
| Eight clients combined, tok/s | 280.5 | 281.6 | 282.7 |

The 4K requests reached the first token in 922, 925 and 917 ms. Prefill rose 8.2% over the previous AM4 run. The GPU-only 16K prompt and short decode steps are outside the changed path. Eight clients reached 264.2, 305.1 and 281.6 tok/s after the short checks, with no cooling pauses in the bursts. The 44-token prompt reached the first token in 198 ms and generated 141.2 tok/s. The code prompt returned one token in 552 ms.

All 12 correctness checks, 126 workflow turns, 18 file rewrites and live Pi and Hermes tool calls passed. One, two and four agents took 1.22, 1.98 and 2.80 s respectively for six turns per agent. Peak junction and CPU temperatures were 85 °C and 68.25 °C, with 0 MiB of swap growth.

## HTTP and agent results on 28a77f7

The [AM4 launcher](#am4-profile) ran the [full three-round protocol](#http-and-agent-results-on-3f54b1e) with the Uncensored MXFP4_MOE model, a local expert profile, Q8_0 MTP, a 65,536-token context, eight slots, a 512 MiB prefix cache and `MOEON_JUNCTION_C=84`. This [run on the Ryzen 7 5700X](results/am4-mxfp4.json) used a batch limit of 16,384 and `--hot 174`. GPU junction started at 55 °C and the CPU at 52.4 °C. Peaks during the complete suite were 85 °C and 69.5 °C with no swap growth.

Medians include cooling. All timed prompts started with zero cached tokens. [Pyroclast 0.6.21](#comparing-the-previous-engine) used different settings and generated different continuations on this host. Its column uses the earlier saved runs.

| Measurement | moeon AM4 | Earlier Pyroclast |
| --- | ---: | ---: |
| 4K prefill, tok/s | 4,229 | 4,381 |
| 4K first token | 0.997 s | 0.963 s |
| 4K generation, tok/s | 136.6 | 157.4 |
| 16K prefill, tok/s | 4,464 | 4,961 |
| 16K first token | 3.694 s | 3.327 s |
| 16K generation, tok/s | 133.8 | 155.5 |
| Eight clients combined, tok/s | 280.5 | 282.7 |

The short prompt reached its first token in 197 ms and generated 140.5 tok/s. The code prompt returned a single token in 555 ms. All 12 instruction, reasoning and tool checks passed. The following eight-client bursts reached 245.8, 280.5 and 280.7 tok/s including prefill, with 277 ms median cooling. In the [shorter protocol](#first-am4-profile-comparison) the same server build went straight from long prompts into the bursts and reached a median 248.1 tok/s. Workload order and thermal history matter.

The [workflow](../tools/workflow.py) completed 126 of 126 turns. Each client had six turns. One, two and four clients took a median 1.23, 1.98 and 2.81 s respectively across three rounds. All 18 [whole-file rewrites](../tools/edits.py) matched exactly. Pi read a local file through a tool and Hermes called a test ticket lookup. Both returned the expected verification phrase. The server handled 201 requests in total.

## Keeping attention scores in registers

The [sparse index selector](../crates/moeon-hip/kernels/index.h) finds the 2,048 highest scores by comparing one byte at a time. For up to 65,536 keys, a 1,024-thread workgroup can keep the scores in registers through all four passes. Each of the original 256 lanes splits its positions into four consecutive pieces. The final scan counts both higher scores and ties in the original order. Longer rows use the streaming selector. For more than 64 queries, Moeon keeps the streaming path through 8,192 keys and above 32,768.

The [index test](../examples/index.rs) matched all 31 cases, including 65,536 equal scores and a row one key beyond the largest cached size. Times below include the launch and synchronization amortized across five calls for small batches and a single call for 507 queries.

| Queries × visible positions | Previous selector | Cached selector |
| --- | ---: | ---: |
| 3 × 4,096 | 14.9 µs | 10.6 µs |
| 1 × 16,384 | 19.6 µs | 13.3 µs |
| 3 × 16,730 | 20.9 µs | 13.9 µs |
| 507 × 16,384 | 174.8 µs | 110.7 µs |
| 1 × 65,536 | 48.5 µs | 32.0 µs |

With 509 queries over 4,096 keys the streaming path took 66.7 µs and the cached path took 75.4 µs. The [full GPU replay](#matched-memory-and-score-check) matched all 13,107,200 logits and 132 proposed tokens. Active time for the first 16,360-token prompt was 3.547 s against 3.554 s in the previous run. Cooling differed between runs, so this single observation gives little evidence about wall time.

## Lending draft memory to the target

The MTP block has two 816 MiB arrays of MXFP4 weights. Neither is needed to update draft keys while the target processes tokens. With `MOEON_DECODE_CACHE=1`, the server can [lend both arrays](../crates/moeon-core/src/engine/draft.rs) to the target when at least six lanes are active, none needs neural drafting and no other prompt is suspended. The loan adds up to 512 temporary expert slots. At a batch limit of 16,384, this brings capacity to 1,050 during decode and 713 through 4,096 rows.

The first neural proposal after a loan waits for both streams, clears the temporary slot maps and uploads the original weights from the open draft GGUF. Keep that file unchanged while the server runs. The [workspace check](../examples/workspace.rs) includes two loans, a return on demand, a return when the cache is disabled, and continued generation. With GPU experts, all 28,049,408 logits at the 4K batch limit and 31,981,568 at 16K matched the control. All 296 proposed IDs matched in each test. The first four-step proposal for eight lanes took 72 and 73 ms respectively, including restoration. A cold file cache can add disk time.

In a fixed replay, eight streams each consumed a 42-token prefix and 112 further tokens. A second burst used a different offset into the same documents. Each pair of bursts started with the expert profile restored and the same space reserved for state, leaving 4,550 permanent slots. The two control pairs together ran at 273.2 tok/s. Lending the draft only during decode gave 294.3 tok/s. Keeping those slots through short prompts gave 298.8 tok/s, with mean transfers per burst falling from 15,990 to 13,632 expert pairs. All rates include prompt processing and thermal pauses. With eight CPU workers, two of 1,792 top token choices changed in the last comparison. Mixed placement can change FP32 rounding.

### Eight HTTP clients with and without a loan

Each server started with the [16K settings](#http-comparison-after-recurrent-filtering) and handled a short warmup followed by four bursts of eight clients. Each client generated 128 tokens. The loan ran first. Both runs ended with 4,535 permanent slots.

| Measurement | Before lending (`f73b8cd`) | With lending |
| --- | ---: | ---: |
| Temporary slots after decode | 538 | 1,050 |
| Median throughput, tok/s | 263.9 | 295.1 |
| Throughput range, tok/s | 259.7–267.2 | 294.3–298.2 |
| Median time until all clients started | 323 ms | 301 ms |
| Median of per-client p95 token gaps | 34 ms | 31 ms |
| Median pairs copied per burst | 19,862 | 16,431 |
| Total cooling | 34 ms | 47 ms |

Twenty-five of 32 responses matched. The GPU junction and CPU started at 51 and 54.9 °C for the control and 56 and 48.1 °C with lending. Peaks were 84 and 69.0 °C, and 83 and 68.6 °C respectively. Swap use stayed flat.

Workload order matters. A separate run began by alternating three 4K and three 16K prompts. The respective medians were 4,203 and 4,496 tok/s for prefill, 0.999 and 3.666 s to the first token and 142.2 and 134.8 tok/s for generation. All six responses matched the [earlier run](#http-comparison-after-recurrent-filtering). The subsequent eight-client bursts ran at 250.3, 250.3 and 268.9 tok/s with 285, 621 and 313 ms of cooling. Fifteen of 24 concurrent responses matched. The [historical Pyroclast result](#comparing-the-previous-engine) was 282.7 tok/s on this host with different launch settings.

## Adjusting work per wave for short batches

The [six GDP projections](../crates/moeon-hip/kernels/short_gdp.h) now assign one output per wave for one to three inputs, two for four to six and four for the eight-input kernel. The last kernel also covers partial groups. In a sweep over six rotating copies of the weights, two inputs took 73.6 µs against 79.1 µs and eight took 96.0 µs against 110.0 µs. The [vector expert up projection](../crates/moeon-hip/kernels/vector.h) processes two rows per wave for both single and paired jobs. Each wave unrolls all three stripes of 256 inputs.

The gains were smaller with the CPU and GPU working together. On the [404-token replay](#timing-the-same-404-token-continuation) the two controls took 13.840 and 13.842 ms per target step. Changing only GDP gave 13.805 and 13.839 ms. Changing both took 13.723 ms. The full prompt scores and all 34,386 verification fields matched. These tests used 4,648 permanent slots after a reset before each replay.

A separate replay used eight fixed streams, each with a 42-token prefix followed by 128 forced tokens. With 4,550 permanent and 538 borrowed slots, the controls ran at 262.1 and 262.0 tok/s including prefill. The two changes together gave 263.2 tok/s. All compact scores matched, with the same 17,162 expert transfers and 21,669 CPU rows during generation. See the HTTP measurements separately for generated responses.

## HTTP comparison after recurrent filtering

The `c6e8404` server used `MOEON_BATCH=16384`, `MOEON_HOT=174`, `MOEON_JUNCTION_C=84`, a 65,536-token context and the tuned AVX2 settings on the same RX 7900 XTX. The benchmark alternated prompt sizes for three uncached requests each, then ran three bursts of eight clients generating 128 tokens each. The medians include cooling.

| Measure | Earlier moeon control | [Packed index](#http-comparison-through-the-packed-index) | After filtering | Historical Pyroclast 0.6.21 |
| --- | ---: | ---: | ---: | ---: |
| 4K prefill, tok/s | 4,092 | 4,139 | 4,239 | 4,381 |
| 4K first token | 1.026 s | 1.014 s | 0.989 s | 0.963 s |
| 4K generation, tok/s | 136.7 | 139.4 | 140.6 | 157.4 |
| 16K prefill, tok/s | 4,030 | 4,280 | 4,461 | 4,961 |
| 16K first token | 4.087 s | 3.849 s | 3.694 s | 3.327 s |
| 16K generation, tok/s | 137.7 | 132.7 | 133.5 | 155.5 |
| Eight clients combined, tok/s | 244.9 | 256.4 | 253.8 | 282.7 |

The 16K prompt rates were 4,496, 4,461 and 4,447 tok/s. All six solo responses matched the [partial allocation screen](#making-room-for-conversation-history). The eight-client bursts reached 242.0, 258.5 and 253.8 tok/s. Fourteen of 24 concurrent responses matched that screen. Permanent capacity varied between runs and mixed CPU/GPU placement can change token decisions. The GPU junction and CPU started at 54 and 50.1 °C and peaked at 84 and 68.4 °C. Swap use stayed flat. The [historical comparison](#comparing-the-previous-engine) used different server settings and generated continuations.

### HTTP comparison through the packed index

The `82a2ddc` run used the same settings, expert profile and three-round protocol. It started at 54 °C junction and 50.4 °C CPU.

The [earlier control](#first-http-screen-at-174-experts) used a cooler start, a 4,096-row batch limit and 176 experts per layer. The [historical server](#comparing-the-previous-engine) also used different settings. The changes improved prefill in this comparison. Long-context generation was slower than the control. Output lengths at 16K were 451, 512 and 512 tokens. All six prompt hashes and all 24 concurrent hashes matched the [same-budget screen](#reserving-pages-for-the-next-step). Median cooling across an entire 16K request fell to 18 ms. The GPU junction peaked at 85 °C, the CPU at 67.6 °C, and swap use stayed flat.

## Filtering and normalizing queries and keys together

The [recurrent filter](../crates/moeon-hip/kernels/recurrent.h) handles four adjacent channels per lane. One wave sees a full 128-element vector, so it can normalize a query or key before writing the filtered output. Value channels keep the original activation without normalization. The filter uses the same FP32 operations as the short path. The separate filter and normalization kernels are still available in reference mode.

The [recurrence example](../examples/recurrence.rs) checked all 388,608 values in a stripe of four conversations. The first started in an earlier stripe and two were only one and two tokens long. A separate 4,096-row timing took 646 µs for the fused operation and 1,265 µs for the original two launches. In the [matched full-model test](#matched-memory-and-score-check), all 13,107,200 logits and 132 draft IDs matched. On a single 16,360-token prompt, preparing the recurrent inputs across the model took 284 ms against 379 ms, and active prefill took 3.55 s against 3.64 s. The first 4,096-token replay was nearly unchanged at 1.17 s.

## Four recurrent state rows per wave

For at least 512 prompt tokens per sequence on average, the [gated delta kernel](../crates/moeon-hip/kernels/recurrent.h) assigns eight lanes to a state row. Each lane holds four groups of four floats and performs the first two reductions locally in the same order as the full wave. A window of three time steps and a fixed 256-thread workgroup let the compiler keep all projected inputs in registers. On gfx1100 the long kernel used 220 vector registers per thread with no spills, compared with 192 and six spills in the previous build. Short prompts and decoding keep the two-row kernel.

The [recurrence example](../examples/recurrence.rs) compared all 16 shapes against the full-wave reference. Outputs, final states and interior checkpoints matched bit for bit. On 4,096 inputs with a checkpoint at 4,003 the long kernel took 2.05 ms against 2.69 ms in the previous run. In the [matched GPU-only test](#matched-memory-and-score-check), all 13,107,200 logits and 132 draft IDs matched. On the first 16,360-token prompt, time attributed to recurrent state updates fell from 325 to 252 ms and active prefill from 3.73 to 3.64 s. The same length packed across five conversations took 3.84 s against 3.97 s.

## Sharing sparse attention keys across queries

For one conversation with at least 256 fresh rows, the [sparse index](../crates/moeon-hip/kernels/index.h) can pack queries and keys after their projections. Each group of eight lanes processes three keys across ten queries. Each lane computes four of the original FP32 partial sums and combines them in the same order as the first two wave exchanges. The attention cache and its precision stay unchanged. Packing uses space below the live attention queries. If the history exceeds that space or a batch mixes conversations, the index keeps reading the original pages.

The [index comparison](../examples/index.rs) passed all 22 shapes with shuffled pages, partial groups, ties and the 2,048-position causal boundary. For 507 queries over 16,384 keys, packing and scoring took 703 µs against 1,588 µs with paired keys. At 509 queries over 4,096 keys it took 249 µs against 511 µs.

The first 16,360-row pass in the [GPU-only comparison](#matched-memory-and-score-check) spent 169 ms in sparse scoring across the model, down from 286 ms. Active prompt time was 3.73 s with all changes through the packed index. The test matched all 13,107,200 original logits and all 132 draft IDs, including continuation and checkpoint checks.

## Writing packed feed-forward activations

Starting at 2,048 rows, the feed-forward up projection writes the 16-column FP16 fragments that the down projection reads. It still rounds the squared activation to FP32 before converting to FP16. This removes a full FP32 write and reread of the intermediate matrix. The two projections can process different numbers of rows per dispatch because both end stripes on 48-row tile boundaries. The [panels example](../examples/panels.rs) compares these fragments, including zero padding, against a separate activation and packing pass.

The test alternated between tiled projection variants on the same loaded model with 160 permanent experts per layer on average. All variants returned the same full logit vector at 4,096 and 16,360 rows. Using a 3 × 4 wave tile for both dense and shared feed-forward projections reduced the stream time attributed to large panel operations from 314.7 to 303.9 ms at 4K and from 1,125.5 to 1,104.0 ms at 16K. Active time for the whole prompt changed from 1,068.1 to 1,066.5 ms and from 3,817.4 to 3,801.6 ms respectively. These small differences are single observations within the sweep.

## Sleeping through long prefill dependencies

The CPU and a ROCm helper thread could both stay busy while a long GPU queue drained. Blocking events alone left the helper waiting on dependencies between the compute and transfer streams. With CPU temperature monitoring active and at least 1,024 rows, the worker now polls three kinds of events, sleeping for 50 to 300 µs between queries. It waits for routing results, for weights to arrive and for a staging slot to become safe to overwrite. Both streams can still make progress while it sleeps. All temperature limits and checks stay in place.

One warm process ran four passes at each size with GPU experts, 160 permanent slots per layer on average, the local profile, blocking waits and CPU pacing. The new waits ran first and last. The previous waits ran in between. CPU seconds sum all threads, active seconds exclude explicit cooling, and wall time includes it. All 262,144 logits matched at each size.

| Rows | Wait | CPU seconds | Active seconds | Wall seconds |
| ---: | --- | ---: | ---: | ---: |
| 4,096 | Previous | 1.89, 1.97 | 1.049, 1.065 | 1.16, 1.87 |
| 4,096 | Poll events | 0.15, 0.18 | 1.056, 1.044 | 1.06, 1.07 |
| 16,360 | Previous | 7.24, 7.32 | 3.909, 3.925 | 7.73, 8.53 |
| 16,360 | Poll events | 0.63, 0.74 | 3.828, 3.826 | 3.94, 4.54 |

These are repeated fixed prompts. Placement continued to adapt between passes. At 1,024 rows the two modes averaged 612 and 616 ms of active time respectively. Short batches keep the faster wakeup path. The large wall-time benefit above depends on how much cooling the host needs.

The [fixed continuation](#timing-the-same-404-token-continuation) with eight AVX2 workers, a batch of 16,384, 170 experts per layer and the 65,536-entry adaptive draft gave the same full prompt scores and compact verification results across two replays. Average generation was 141.0 and 140.6 tokens/s respectively. The two following 16K prompts ran on the GPU. Mean active time moved from 3.92 to 3.88 s and mean wall time from 6.86 to 4.01 s. The CPU peak dropped from 70.1 to 65.8 °C and the GPU hotspot rose from 82 to 87 °C.

## Packing the FP32 router

For 256 or more rows, the [router](../crates/moeon-hip/kernels/routing.h) packs four experts or four tokens at the same hidden column into a vector. Each wave computes 64 scores for four experts and sixteen tokens. The dot products keep the original column order and FP32 reduction. Moving adjacent columns into one lane would change rounding. Each token uses one wave to select the ten winners, with ties going to the lower expert ID.

The [router example](../examples/router.rs) includes both packing steps in its timings and compares every score with the scalar projection. It passed 18 sizes from one to 16,360 rows, including 255, 256, 257 and 271. The [short routing check](../examples/short_routing.rs) also covers deliberately tied scores. At 64 rows the packed projection took 50.5 µs against 32.6 µs for the 4 × 4 path. At 256 rows it took 88.6 µs against 122.5 µs.

With the [matched memory and score check](#matched-memory-and-score-check), routing across 28 layers went from 58.6 to 37.5 ms at 4,096 rows and from 230.4 to 141.3 ms at 16,360. The second packed 16,360-row pass took 142.7 ms against 232.4 ms. These are stream timestamps for routing alone. All 13,107,200 logits and 132 draft IDs matched the original engine.

## Sharing scratch space across a 16K prompt

The [scratch layout](../crates/moeon-core/src/engine/scratch.rs) keeps all 16,360 tokens in a single routing pass. Each recurrent layer packs the activations once, then projects and filters a stripe of rows at a time. At each boundary the three previous raw rows and recurrent matrix stay with the conversation. Checkpoints use the original sequence offsets. The results occupy only half the width of the inputs, so writing them behind the next unread row is safe.

The same space later holds attention scores, feed-forward activations or expert results. In the expert phase all ten ranks remain available for the original ordered reduction. A 16,384-row batch needs 632 MiB for this allocation. The five buffers it replaces used 2,496 MiB. Residual streams, the shared output, latent routes and transfer descriptors have longer lifetimes and remain separate.

### Matched memory and score check

With the Q8_0 draft, sparse GPU experts, the same local expert profile, a 65,536-token context, a 16,384-row batch and 135 permanent experts per layer on average, free VRAM after loading increased from 1.84 to 3.66 GiB. Peak VRAM in a paired GPU-only test dropped from 23,707 to 21,847 MiB. The runs used the original engine at `df6a9d3` and the compact layout, both with stream tracing. A single 16,360-token pass took 3.856 and 3.912 seconds respectively. The clear gain here is **1,860 MiB of memory**.

All 262,144 logits at 50 positions and all 132 draft IDs matched bit for bit. Inputs included 4,095, 4,096, 4,097, 6,145, 8,193, 16,360 and 16,384 rows, plus two packed batches of five conversations. The check included continuations from both the final state and interior checkpoints. The [workspace example](../examples/workspace.rs) also checks interrupted execution, resizing and temporary expert placement. With `MOEON_BATCH=16384`, enabling the temporary slots preserved 31,981,568 logits and 296 proposals. At 4K the same check preserved 28,049,408 logits and 296 proposals.

### First HTTP screen at 174 experts

After a warmup, the benchmark alternated fresh 4K and 16K requests for three rounds, then ran three bursts of eight clients generating 128 tokens each. The two servers used the [tuned settings](#http-and-agent-results-on-3f54b1e) with different batch and expert limits. The second started warmer. These medians include cooling.

| Engine and batch / hot | Start junction / CPU | 4K prefill · first token · decode | 16K prefill · first token · decode | Eight clients |
| --- | ---: | ---: | ---: | ---: |
| `df6a9d3` · 4,096 / 176 | 39 / 35.1 °C | 4,092 tok/s · 1.026 s · 136.7 tok/s | 4,030 tok/s · 4.087 s · 137.7 tok/s | 244.9 tok/s |
| Compact · 16,384 / 174 | 52 / 48.1 °C | 4,028 tok/s · 1.042 s · 137.7 tok/s | 3,619 tok/s · 4.783 s · 121.6 tok/s | 247.1 tok/s |

The 16K server loaded 4,872 permanent slots with 0.25 GiB free. After the bursts it reported 4,380 permanent and 538 temporary slots, against 4,575 and 341 in the control. These counts include empty slots. The 16K requests transferred a median 14,688 expert pairs against 19,636, including generation. Their median cooling time grew from zero to 0.744 s across the entire request. Output lengths were 451, 512 and 512 tokens against 512 in all three control runs. This screen alone gives no reason to switch the launcher default.

### Reserving pages for the next step

The server bounds new attention pages by the pending rows, possible proposals and two partial pages per session. It reserves the verification bank only when the engine still needs to allocate one. The margin for other allocations stays in place. A suspended pass with live checkpoints can still require a second bank.

Repeating the 16,384 / 174 screen with this budget left 4,520 permanent and 538 temporary slots after the bursts. The three 16K output hashes matched the compact run above. Median transferred pairs for those requests fell from 14,688 to 14,096. The 4K answers changed with the new CPU/GPU placement. The second test also had 3.219 s of median cooling per 16K request, so the transfer count alone does not establish a latency win.

## Single-batch budget for 16K prompts on 6ea5baf

All three launch budgets used the saved `6ea5baf` release binary. Each column is one fresh quick screen (one warmup, one 4,096-token prompt and one 16,360-token prompt) with the tuned launcher defaults, a Q8_0 MTP head, adaptive drafting, eight workers, 62% CPU share, 384 prefill CPU rows, a 512 MiB cache and a 65,536-token context. Each row reports a single observation. The two configurations with fewer experts skipped the eight-client burst. Starting GPU junction / CPU temperatures were 42 / 39.25 °C, 43 / 38.875 °C and 35 / 35.375 °C respectively.

| `--batch` / `--hot` | Free VRAM at load | 4K prefill tok/s | 4K TTFT s | 4K decode tok/s | 16K prefill tok/s | 16K TTFT s | 16K decode tok/s | Request cooling s | Peak junction / CPU °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 / 176 | 0.69 GiB | 3,890.9 | 1.0757 | 136.57 | 4,052.1 | 4.0638 | 132.54 | 0.043 | 75 / 62.75 |
| 4,096 / 135 | 4.28 GiB | 3,716.3 | 1.1271 | 122.98 | 3,863.5 | 4.2619 | 123.09 | 0.069 | 76 / 63.5 |
| 16,384 / 135 | 1.84 GiB | 4,027.8 | 1.0392 | 137.68 | 4,145.6 | 3.9755 | 131.31 | 0.000 | 72 / 62.125 |

Raising `--batch` from 4,096 to 16,384 at the same `--hot 135` cut free VRAM by 2.44 GiB, matching the 2,484 MiB nominal increase from the workspace buffers. The single 16,384-row pass completed the 16,360-token prompt faster than four 4,096-row chunks in this round, but it only leaves 1.84 GiB free at `--hot 135`. Reaching `--hot 174` would require saving roughly another 1.6–1.7 GiB of batch-scaled scratch. The 16K workspace check matched all 28,049,408 logits and 296 proposed token IDs bit for bit. No kernel or layout change was retained from this measurement; the next step is striping GDP projections, filtering and recurrent consumption so the `raw` and `z` arenas can shrink.

## HTTP and agent results on 6ea5baf

The [same three rounds](#http-and-agent-results-on-3f54b1e) ran on `6ea5baf` with [two tiers of temporary expert storage](#keeping-experts-across-tool-replies). The [first run](results/workspace-mxfp4.json) followed a series of GPU checks. At the start of model loading, GPU junction was 47 °C and the CPU was 47.9 °C. For comparison, the previous build started at 37 °C and 36.5 °C. The [repeat after six minutes of idle time](results/workspace-mxfp4-idle.json) started at 45 °C and 40.25 °C. All runs used the same cooling thresholds and four-second gaps between cases.

The table gives median time to first token and median generation speed, including cooling. Each timed prompt started with zero cached tokens. The first token can be a reasoning token. The code test generated a single token. Each burst served eight clients with 128 output tokens per client, including prompt processing in the combined rate.

| Workload | Previous build | After GPU checks | After idle |
| --- | ---: | ---: | ---: |
| 44 fresh tokens | 201 ms · 138.1 tok/s | 193 ms · 136.8 tok/s | 193 ms · 138.0 tok/s |
| 1,058 tokens of code | 570 ms | 571 ms | 573 ms |
| 4,096 fresh tokens | 1.034 s · 133.2 tok/s | 1.035 s · 133.9 tok/s | 1.026 s · 133.8 tok/s |
| 16,360 fresh tokens | 4.113 s · 133.0 tok/s | 5.720 s · 121.6 tok/s | 4.280 s · 136.7 tok/s |
| Eight clients combined | 241.7 tok/s | 202.1 tok/s | 233.4 tok/s |

The three warm 16K requests spent 0.63, 1.55 and 3.32 seconds on cooling. After idle, those pauses fell to 0.005, 0.188 and 1.185 seconds. The server counts pauses across the whole request, including generation. Median time to first token after idle was still 167 ms longer than on `3f54b1e`.

Eight clients also saw lower throughput in both runs. The warm bursts paused for 0.63, 0.89 and 1.02 seconds. After idle the pauses were 0.009, 0.019 and 0.248 seconds. Subtracting each burst's cooling time before calculating its rate gives medians of 246.1 tok/s warm and 247.5 tok/s after idle. The table reports what the clients experienced.

All 26 sequential and 24 concurrent output hashes matched between the two runs of `6ea5baf`. The nine short, 4K and 16K generations also had identical pass counts and expert traffic. Compared with `3f54b1e`, seven sequential hashes and ten concurrent hashes changed. The server can assign the same route to different processors as capacity changes. Use [fixed continuations](#keeping-experts-across-tool-replies) to compare the cost of the same tokens.

Both runs passed all 12 instruction, retrieval and tool checks. The first run continued with the [six-turn workflows](agents.md#client-and-workflow-checks) and passed all 126 turns. Median times were 1.27 seconds for one agent, 2.04 seconds for two and 3.18 seconds for four. The four-agent runs included a median of 0.31 seconds of cooling. The [file rewrite check](#rewriting-a-file-through-a-tool) returned 18 exact files. Pooled decode was 227.5 tok/s with source lookup off and 337.0 tok/s with lookup on, both using MTP. Pi read the fixture and Hermes called the ticket tool with the expected argument. Both returned the requested phrases.

The full run peaked at 85 °C GPU junction and 69.75 °C CPU with zero swap growth. The repeat ended after the eight-client bursts.

## HTTP and agent results on 3f54b1e

The [three recorded rounds](results/windowed-mxfp4.json) used a release build of [`3f54b1e`](https://github.com/tuukka-miettinen/moeon/commit/3f54b1e) with the default Rust CPU target, the two Uncensored MXFP4_MOE shards, a matching Q8_0 MTP head and a local expert histogram. The RX 7900 XTX started with 4,928 permanent expert slots distributed across 28 layers and 0.69 GiB free. The host had a Ryzen 7 5700X, 96 GiB DDR4-3200 and ROCm 7.1.

To reproduce the configuration, set the three model and profile paths and build in release mode. The 84 °C junction setting was specific to this monitored test. The launcher leaves the operator's temperature settings alone.

```sh
MOEON_JUNCTION_C=84 MOEON_HOT=176 MOEON_BATCH=4096 MOEON_CACHE_MIB=512 \
  sh examples/xtx-avx2.sh --port 8080
```

This benchmark used the [same external clients and prompt markers](#comparing-the-previous-engine) as the [previous automatic placement runs](results/auto-placement.json). The server stayed loaded. Cases and bursts were separated by four seconds. Each column gives the median of three measurements after warmup. No timed prompt reused cached tokens. First token includes reasoning, queue time and HTTP overhead. Generation excludes the first token. All times include cooling inside the request.

| Fresh tokens | First token | First visible answer | Whole request | Generation |
| ---: | ---: | ---: | ---: | ---: |
| 44 | 201 ms | 3.093 s | 3.841 s | 138.1 tok/s |
| 1,058 of code | 570 ms | 570 ms | 570 ms | One token |
| 4,096 | 1.034 s | 2.810 s | 3.877 s | 133.2 tok/s |
| 16,360 | 4.113 s | 6.880 s | 7.933 s | 133.0 tok/s |

The 16K prompt used four chunks, with 502, 512 and 512 tokens generated in the three rounds. The last two hit the cap. Eight simultaneous clients each generated 128 tokens. The three bursts reached 223.1, 251.4 and 241.7 tok/s combined, counting prefill. The median time until all eight streams had started was 335 ms.

The [historical Pyroclast runs](#comparing-the-previous-engine) reached 157.4 tok/s at 4K, 155.5 tok/s at 16K and 282.7 tok/s across eight clients. Their first tokens took 0.963 s and 3.327 s on the long prompts. The server configurations and generated continuations differ. Even against the previous moeon run, six of 26 sequential text hashes and eight of 24 concurrent hashes changed. Use fixed inputs and continuations to isolate kernel performance.

All 12 instruction, retrieval and tool checks passed. The next test replayed [six-turn workflows](agents.md#client-and-workflow-checks) with 32 fixture rows and markers 619010 through 619018, rotating two, one and four agents three times. All 126 turns passed. Median elapsed times were 1.29 s for one agent, 2.09 s for two and 2.92 s for four. The [rewrite test](#rewriting-a-file-through-a-tool) returned the exact file in all 18 requests across raw, numbered and nested inputs. Pooled decode rates were 224.6 tok/s with lookup off and 338.2 tok/s with lookup on. Both modes retained MTP.

Pi read the isolated file and returned its phrase. Hermes called the single registered ticket tool with the expected argument and returned the tool's phrase. The external monitor covered the whole run through shutdown. GPU junction peaked at 84 °C, the CPU reached 66 °C and swap usage did not grow.

## Windowed staging, sleeping CPU pool, fused MQA and prefill pacing

These changes built on `4ed57ca` and passed `examples/verify` with exact scores on the RX 7900 XTX and Ryzen 7 5700X (96 GiB DDR4-3200, ROCm 7.1, 283 W cap, peak junction below 85 °C, zero swap growth). Treat the historical single-stream decode replays below as timings. The earlier replay harness could report zero error without loading reference scores. The [paired workspace measurements](#keeping-experts-across-tool-replies) required a complete reference.

1. **Sleeping AVX2 worker pool & sorted short-batch host jobs** (`crates/moeon-router/src/host.rs`, `residency.rs`):
   - Replaced Rayon busy-wait spinning with a custom condvar-sleeping pool (caller as worker 0, ~1.5 µs spin then park) and enabled `1..=4` duplicate-expert `up` grouping across all batch sizes, with short-batch `host` jobs sorted by expert ID.
   - Sparse 16%-density CPU microbenchmark (`examples/host`): 7 workers improved from `69.6 / 66.4 / 60.8` to `42.5 / 37.7 / 38.8 µs/expert` (**36–43% faster**), reaching `40.8 GB/s` dense.
   - Fixed 8-lane replay (8 diverse source files, 113 steps): active rate rose from `219.4` to `226.5 tok/s` (+3.2%) with 5–7% fewer CPU ticks; fixed 4K single-stream decode replay improved from `129.8` to `132.3 tok/s`.
2. **Double-buffered windowed staging ring & global non-uniform permanent residency** (`residency.rs`, `model.rs`, `engine.rs`):
   - Replaced the full `512 - hot` staging allocation (`~1.12 GiB`) with a 128-pair (`2 × 64` wave) double-buffered staging ring (`408 MiB`, freeing `~717 MiB` of VRAM permanently), distributed permanent slots non-uniformly across the 28 routed layers by global `.eprof` frequency, and updated `reserve`/`replenish` for lossless dynamic slab borrowing.
   - Raised permanent pre-primed experts with MTP loaded from `4,452` (`159/layer`) to `4,984` (`178/layer`, per-layer `154..=223`, `0.52 GiB` VRAM free; `examples/xtx-avx2.sh` defaults to `--hot 176` = `4,928` permanent experts with `~0.70 GiB` free).
   - Fixed 8-lane replay at `--hot 192` (5,376 permanent experts, no MTP, `share=56%`): jumped from `219.4` to **`263.6 tok/s` active (+20.1%)** with 31.7% fewer CPU ticks (`2,950 → 2,016`, peak GPU `80 °C`, CPU `68.9 °C`).
   - Fixed 4K single-stream decode replay (`--hot 178`, with MTP): improved to **`135.2 tok/s`** (`14.01 ms` target + `1.48 ms` draft, peak GPU `78 °C`, CPU `65.3 °C`).
3. **Fused short-batch MQA projections** (`packed.h`, `engine.rs`):
   - Fused `q`, `k`, `v`, `idx_k`, and Q8 `idx_p` into `mqa_proj1..8` (and `k`, `v`, `idx_k` into `mqa_kv1..8`) using `double_row`, eliminating 32 launches/pass on target MQA and 2 launches/token on MTP draft.
   - Fixed 4K single-stream decode replay improved to **`136.1 tok/s`** (`13.93 ms` target + `1.46 ms` draft).
4. **Prefill `mqa_sum4`, shared GDP `panel_x`, and non-draining periodic thermal polling** (`mqa_tiles.h`, `engine.rs`, `thermal.rs`):
   - Added 4-column `mqa_sum4` (39–43% faster attention value sum), shared FP16 `panel_x` across the four GDP input projections, and switched normal-mode `Monitor::pace` to periodic non-draining temperature polling (still enforcing the `<90 °C` stop and `MOEON_JUNCTION_C` cooling pauses without draining the GPU pipeline on every large kernel).
   - Fixed prefill replay (`batch=16384`, `hot=145`, `MOEON_JUNCTION_C=82`, peak GPU `84 °C`, CPU `70.8 °C`, `0.00e0` max error):
     - **4K prompt (4,096 tokens)**: `1,218 ms → 1,034.5 ms` (**`-184 ms`**, `3,959 tok/s`, `0.0 ms` pause).
     - **16K prompt (16,360 tokens, single chunk)**: `4,972 ms → 3,991.9 ms` (**`-980 ms`** vs prior single-chunk trace, `4,098 tok/s`, `0.4 ms` pause).

### Measured regressions and rejected experiments (not merged)

- **Smaller Q8 and recurrent workgroups.** With three inputs, four waves per workgroup moved the 3,072 to 4,096 projection from 22.73 to 22.05 µs and the reverse projection from 20.42 to 20.79 µs. The fastest short recurrence took 5.72 µs against 5.80 µs. These isolated results provided little reason to change dispatch.
- **Prefill panel and expert variants.** A traced 4,096-token replay took 971 and 979 ms of active time in the two control runs. Alternative panel shapes took 973–987 ms, two- and four-step expert column loops took 987 and 1,001 ms, and two staging variants took 974 and 1,022 ms. All matched the full 262,144-score reference. None beat both controls.
- **Aligned Q8 packets (`Word4`/`Scale4` 544-byte super-blocks & 2-row aligned packets)**: Bit-exact on `examples/verify`, but neutral on decode (`11.280 ms` vs `11.287 ms` on 100%-resident ablation) because RDNA 3 already coalesces existing `duo`/`gdp` loads at `690–750 GB/s`. Not merged to keep the kernel set lean.
- **2-wave-per-row `split2` Q8 decode**: Regressed `+0.84 ms/step` on `shared_ffn` / `gdp.out` due to 4× higher activation reads and LDS sync overhead vs `double_row`.
- **Tiny decode kernel fusions & direct mapped PCIe descriptors**: Fusing `read`/`write_streams`, `combine`, and `gdp_out`+`norm_values` was neutral (`+0.002` to `+0.112 ms`); direct PCIe descriptor reads regressed `+0.90 ms/step`.
- **Async background promotion of all CPU misses**: Regressed `+2.70–2.83 ms/step` due to DDR4-3200 contention between background PCIe DMA (`34.7 → 53.6` copies) and AVX2 CPU reads (`71 → 99` jobs).
- **2-row AVX2 unroll (`rows_pair`)**: Spilled 17 > 16 YMM registers and regressed dense host GEMV (`113 → 139 µs/expert`).
- **LDS-tiled WMMA `panel_lds` (96×128)**: Regressed prefill +38% (`1,040 → 1,419 ms` at 4K, `3,992 → 5,893 ms` at 16K) due to `28 KiB` LDS pressure and two workgroup barriers per `k=32` tile vs register-streaming `panel34`.
- **FP16 WMMA `index_wmma` & `gate4x4_f4`**: `index_wmma` saved `117 ms` active at 16K (`3,992 → 3,875 ms`) but introduced `0.73` max logit drift from FP16 query rounding near the top-2048 cutoff; `gate4x4_f4` was neutral (`3,992 ms`) with `1.0` drift from summation reordering. Both deferred to preserve exact agreement.

## Standard mode on the Radeon RX 7900 XTX

The [three recorded rounds](results/standard-mxfp4.json) on [7325042](https://github.com/tuukka-miettinen/moeon/commit/7325042) used the same executable source, Uncensored MXFP4_MOE weights, Q8_0 MTP head, expert profile and test inputs as the [adaptive quiet run](#quiet-mxfp4-with-adaptive-drafting). This time the server used its normal pacing. The power limit and fan curve were unchanged. Normal mode also changes how the CPU waits for GPU work, so the difference covers both effects.

To repeat the configuration on a free GPU, follow the [setup guide](setup.md) and set `MOEON_MODEL`, `MOEON_MTP` and `MOEON_EXPERT_PROFILE` to your own files. The Ryzen 7 5700X host had 96 GiB DDR4-3200 and ROCm 7.1. Use a target CPU compatible with your own host when building.

```sh
RUSTFLAGS="-C target-cpu=znver3" cargo build --release --locked
unset MOEON_QUIET
MOEON_CPU_WORKERS=4 MOEON_CPU_SHARE=35 MOEON_MTP_VOCAB=65536 MOEON_MTP_ADAPTIVE=1 \
  target/release/moeon serve nemochonk --port 8080 --batch 4096 --hot 144 --cache-mib 512
```

| Fresh tokens | First token | Prefill tok/s | Generation tok/s | First visible answer | Whole request | Cooling within request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 44 | 284 ms | 174 | 87.79 | 4.63 s | 5.61 s | 0.31 s |
| 1,058 of code | 879 ms | 1,206 | — | 879 ms | 880 ms | 0.00 s |
| 4,096 | 1.83 s | 2,297 | 82.28 | 5.19 s | 7.40 s | 1.09 s |
| 16,360 | 7.96 s | 2,064 | 78.20 | 12.48 s | 14.55 s | 3.54 s |

Each column is a median. The four-second gaps between cases are outside the timings. Every timed input had zero cached tokens. Prefill counts fresh tokens divided by the server's prompt time. The first token can be reasoning. Generation includes the reasoning and answer tokens after the first token. The code check requests one token. All cooling pauses during the request count toward the result.

The nine individual chat responses matched their quiet-mode counterparts exactly, including reasoning. Median generation increased by 62% on short prompts, 65% after 4,096 tokens and 79% after 16,360 tokens. On the 4,096-token case, the first visible answer arrived 2.83 seconds sooner. [Earlier Pyroclast runs](#comparing-the-previous-engine) on this computer generated 157.4 tokens/s on that case, with a higher temperature target. The gap is still substantial.

The eight-stream bursts produced **143.17 tokens/s combined** at the median, counting prompt processing and 128 generated tokens for each client. The last stream started in 526 ms. All 12 instruction, retrieval and tool checks passed. All 24 concurrent text hashes matched the quiet run.

The hottest GPU reading was 84 °C at the junction, and the GPU fan peaked at 1,213 RPM. Swap usage stayed flat. The full suite completed and the server recorded all 50 requests before a separate workflow began. During that extra test a development supervisor stopped the server at its 72 °C CPU limit. The interrupted workflow is excluded from all figures above. An immediate reload also reached the same CPU limit while loading the final blocks, before serving a request. The supervisor runs outside moeon. Its CPU limit and the GPU limits are independent.

## Quiet MXFP4 with adaptive drafting

[Three further rounds](results/quiet-adaptive-mxfp4.json) on [a635669](https://github.com/tuukka-miettinen/moeon/commit/a635669) used the [same settings and prompts](#quiet-mxfp4-baseline) plus `MOEON_MTP_ADAPTIVE=1`. Changes since the baseline include the adaptive draft length, earlier scheduling of expert groups, a CPU scale table, changes to memory use during loading and an interleaved vocabulary projection. This measures the combination.

| Fresh tokens | First token | Prefill tok/s | Generation tok/s | First visible answer | Whole request | Cooling within request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 44 | 324 ms | 156 | 54.24 | 7.10 s | 9.21 s | 2.47 s |
| 1,058 of code | 925 ms | 1,146 | — | 925 ms | 925 ms | Unavailable |
| 4,096 | 2.36 s | 1,792 | 49.95 | 8.02 s | 11.74 s | 3.62 s |
| 16,360 | 10.67 s | 1,544 | 43.81 | 18.92 s | 22.26 s | 8.37 s |

Each column gives a median. The generation rate includes reasoning tokens. The first visible answer is the first ordinary content delta. Both clocks start when the client sends the request. The 1,058-token check asks for one token, so it has no generation rate. On these three short completions the client read server counters before the last update. The missing counters are null in the data. Client timings and the streaming response's own prefill statistics were available.

The median across three bursts was **88.93 tokens/s combined** for eight simultaneous clients, including prompt processing. The last stream started in 605 ms. Peak sensor readings including shutdown were 73 °C at the GPU junction, 60.1 °C on the CPU and 941 RPM for the GPU fan. The external monitor observed no growth in swap use.

All 12 sanity checks passed. Compared with the [earlier moeon baseline](#quiet-mxfp4-baseline), 25 of the 26 individual responses matched in visible content and tool arguments after dropping generated call IDs. This includes the two warmups. The first short explanation changed. In the concurrent tests, 21 of 24 streamed text hashes matched the corresponding earlier moeon responses. The timing comparisons include some different generated sequences.

For context, the [historical Pyroclast runs](#comparing-the-previous-engine) after 4,096 fresh tokens had a median first token at 0.963 seconds, first visible answer at 2.40 seconds and completion at 3.46 seconds. The 157.4 tokens/s is the single-stream generation rate after the first token. Dividing the remaining output token count by the client time between first token and completion also yields 157.4 tokens/s at the median. Output counts ranged from 358 to 404 in those six requests and from 404 to 473 here. The generation rate is specific to these record summaries. An agent alternating between code and tools has a different workload.

## Quiet MXFP4 baseline

[Three recorded rounds](results/quiet-mxfp4.json) on [79c05f0](https://github.com/tuukka-miettinen/moeon/commit/79c05f0) used a Radeon RX 7900 XTX, Ryzen 7 5700X, 96 GiB DDR4-3200 and ROCm 7.1. The server used the Uncensored MXFP4_MOE checkpoint, a matching Q8_0 MTP file, a local [routing profile](#build-a-local-expert-profile), eight slots and a 65,536-token context. To try the same settings on a free GPU, set `MOEON_MODEL`, `MOEON_MTP` and `MOEON_EXPERT_PROFILE` to your own model directory and files as described in the [setup guide](setup.md).

```sh
RUSTFLAGS="-C target-cpu=znver3" cargo build --release --locked
MOEON_QUIET=1 MOEON_CPU_WORKERS=4 MOEON_CPU_SHARE=35 MOEON_MTP_VOCAB=65536 \
  target/release/moeon serve nemochonk --port 8080 --batch 4096 --hot 144 --cache-mib 512
```

These are medians after warmup. Each test sent a fresh prompt with zero cached tokens. TTFT measures client time to the first generated text, which may be reasoning. Server prefill uses the number of fresh tokens. Generation excludes the first token. The code check requests a single token. All cooling pauses during a request count toward the result.

| Input | TTFT | Prefill tok/s | Generation tok/s | Whole request | Cooling within request |
| --- | ---: | ---: | ---: | ---: | ---: |
| 44 tokens | 325 ms | 152 | 48.0 | 10.07 s | 3.32 s |
| 1,058 tokens of code | 993 ms | 1,068 | — | 0.99 s | 0.09 s |
| 4,096 tokens | 2.46 s | 1,715 | 46.3 | 12.50 s | 4.43 s |
| 16,360 tokens | 11.20 s | 1,471 | 39.6 | 24.03 s | 9.46 s |

Eight simultaneous streams reached **85.5 tokens/s combined** including prompt processing. Each client generated 128 tokens. The last stream started in 654 ms at the median. All 12 instruction, retrieval and tool checks passed. The hottest GPU sample was 72 °C, the CPU peaked at 65.1 °C and the highest observed GPU fan speed was 908 RPM. A cooler run, fewer generated tokens and a different expert profile can all shift these numbers.

### Comparing the previous engine

The external [chat](https://github.com/tuukka-miettinen/Pyroclast/blob/linux-avx2/tools/bench.py), [code](https://github.com/tuukka-miettinen/Pyroclast/blob/linux-avx2/tools/bench_prefill.py) and [concurrent](https://github.com/tuukka-miettinen/Pyroclast/blob/linux-avx2/tools/bench_agents.py) clients supplied the test bodies and scoring functions. The benchmark used loopback HTTP, four seconds between cases or bursts, greedy generation and the same record counts as the [saved Pyroclast 0.6.21 runs](https://github.com/tuukka-miettinen/Pyroclast/tree/linux-avx2/docs/bench-results/mainframe-ddr4-3200-20261226/upstream-0621). The chat prompts allowed 512 tokens with low reasoning effort. The sanity checks used a 256-token cap and disabled reasoning. The nonces and per-request counts are in the data file. For a self-contained alternative use [the public replay](#repeatable-http-measurements), which uses its own prompts.

The older engine on this computer was faster. Its two recorded runs had a pooled median of 963 ms at 4k, 3.33 seconds at 16k and 282.7 tokens/s across eight clients. Single-stream generation at 4k was 157.4 tokens/s. It had a different memory layout and context configuration, with GPU junction peaks of 87–88 °C. Both engines passed the same 12 checks. The concatenated streamed text matched exactly for 11 and 14 of 24 concurrent responses against the two saved runs. Those runs agreed with each other for 15 of 24 responses. Exact text agreement and passing a task are separate measurements.

The following sections record individual changes in development order. Runs with different token caps, draft settings or temperatures are useful for diagnosis but should be compared within each experiment.

## First kernel pass

These are single observations on one RX 7900 XTX with a 283 W limit, a Ryzen 7 5700X, 96 GiB DDR4-3200 and ROCm 7.1. The model was the two-shard Uncensored MXFP4_MOE checkpoint, with 144 of 512 experts per routed layer cached on the GPU. The server used 32,768 positions, eight slots and a release build targeting Zen 3. No draft model was active. Model loading is excluded.

The same external [chat benchmark client](https://github.com/tuukka-miettinen/Pyroclast/blob/linux-avx2/tools/bench.py) tested both builds over loopback. The code check requests a single token after 1,058 fresh tokens. The longer cases use greedy sampling, low reasoning effort and a 512-token generation cap. The 4k and 16k cases use 289 and 1,165 filler records. Each measured request had zero prefix hits. The server's prefill clock starts at admission. Client time to first token (TTFT) also includes HTTP, tokenization and queue time.

| Fresh tokens | Initial TTFT | Tuned TTFT | Initial → tuned prompt tok/s | Initial → tuned generated tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 44 | 456 ms | 439 ms | — | 45.8 → 57.8 |
| 1,058 | 5.647 s | 1.351 s | 187.5 → 783.1 | — |
| 4,096 | 19.157 s | 2.694 s | 214.3 → 1,539.2 | 32.9 → 52.7 |
| 16,360 | 74.559 s | 11.856 s | 219.6 → 1,383.6 | 31.9 → 51.5 |

The initial server used 256-row chunks. The tuned server used 4,096 and a previously collected local expert histogram. The 4k answers had 374 and 421 output tokens. The 16k answers had 476 and 503. These are engineering checkpoints with multiple changes, different generated continuations and no error bars. The sampled junction peaks over the two runs were 85 and 82 °C. An earlier intermediate configuration hit the internal 90 °C stop during a long test. The next revision added earlier pacing for large dispatches.

### Where time went

| Cumulative changes | 4,096-token TTFT |
| --- | ---: |
| Initial vector kernels | 19.157 s |
| Tiled Q8 projections, 1,024 rows | 12.099 s |
| Grouped MXFP4 matrix kernels, 4,096 rows | 4.627 s |
| Device routing and overlapped transfers | 3.169 s |
| Split decode attention and histogram seeding | 3.140 s |
| Tiled prefill attention and revised pacing | 2.694 s |

The router uses the original floating-point gates. It sends back only ten choices and weights per row. A second HIP stream stages missing experts while attention and the shared feed-forward layer run. A separate staging area keeps the long-prompt working set from evicting every popular expert. The optional `MOEON_EXPERT_PROFILE` environment variable accepts a local NCEPROF1 histogram with 28 rows of 512 counts. The cache also adapts online.

The [RDNA 3 wave matrix instructions](https://gpuopen.com/learn/wmma_on_rdna3/) use half-precision operands and float accumulators during prefill. The stored weights retain the checkpoint's quantization. Rounding can affect a close token choice. Set `MOEON_REFERENCE=1` to skip matrix tiles when comparing with the vector path. The vector path still uses half-precision KV storage and split attention. A smoke test and a task check are both important.

| Isolated dispatch | Vector | Accelerated | Relative L2 error |
| --- | ---: | ---: | ---: |
| MXFP4 projections, groups of 16 | 2,744 µs | 357 µs | 0.000257 |
| Attention, one query after 30,720 positions | 745 µs | 35 µs | 0.000001 |
| Attention, 512 queries after 16,000 positions | 20,204 µs | 1,127 µs | 0.000245 |

Reproduce the isolated comparisons with `cargo run --release --example tiles` and `cargo run --release --example attention`. These short synthetic GPU microbenchmarks exclude model loading, traffic to host RAM and token sampling. Run them on an idle device with external temperature monitoring.

### Quiet operation

Run `MOEON_QUIET=1 moeon serve nemochonk --batch 2048 --cache-mib 512`. This spaces work based on sensor readings and fan RPM. It changes no hardware settings. Inspect `/stats` for sensor peaks, fan speed and time spent paused. If the driver exposes no fan tachometer the reported RPM is zero.

Quiet mode asks [HIP to yield during waits](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.0/reference/hip_runtime_api/modules/device_management.html) and sleeps between checks on long prefill dispatches. On Linux systems with `k10temp`, it also reads the CPU temperature and pauses at 67 °C until that reading falls below 66 °C. These are pacing points. Readings can overshoot between samples. Time spent cooling counts toward latency and can easily outweigh a kernel improvement. Historical measurements before CPU pacing used GPU feedback alone.

`/stats` reads current temperatures and GPU fan speed even between requests. The `sensors` array, `fan_rpm` and `peak_fan_rpm` describe the GPU. The separate `cpu_sensor` field reports CPU temperature and is null when CPU monitoring is unavailable. For CPU fan speed, check the motherboard’s CPU fan reading. Peaks include the worker's samples. Read failures are reported in `sensor_error`.

In a separate quiet trial with 64 generated tokens the 4,096-token prompt took 5.129 s to first token and generated at 22.7 tok/s. The subsequent two-client `python3 tools/agents.py --clients 2 --rows 32 --marker phase1` run took 3.83 s wall time. Both clients called the right tool, used its result and reused 114 tokens each. The combined run peaked at 53 °C edge, 68 °C junction, 68 °C memory and 829 RPM. These observations depend on the machine, ambient temperature and fan curve.

## Verified copies

When a model repeats code, moeon can look up the last few tokens in that conversation and propose the text that followed. Tool output wrapped in JSON and line-numbered listings also supply guesses. Neither transformation touches the model prompt. Each sequence keeps its own index. The engine scores a pending token and its guesses together, samples from the target with the request's normal constraints, and stops at the first discrepancy. Saved recurrent and convolution states allow the next step to resume at that exact position.

Run `cargo run --release --example verify` for a real-weight rollback test. In the first run, two sequences began at 254 and 2,046 positions. Keeping one through five inputs in opposite order on the two lanes gave identical full-vocabulary logits to serial evaluation, including after corrections. This tests a page crossing and switching to indexed attention.

Run `python3 tools/compare.py --rounds 2 --tokens 128` on an otherwise idle server. The script primes the prompt cache, alternates the order of the two modes and checks equality of the response and finish reason, ignoring request-specific tool call IDs. Times below measure generation after the first token. They include cooling pauses. These two-round medians used the quiet configuration above, a warm expert cache and no neural draft.

| Case | Ordinary decoding | Verified guesses | Speedup |
| --- | ---: | ---: | ---: |
| Copy six functions | 3.009 s | 1.196 s | 2.52× |
| Copy from an escaped numbered tool result | 3.248 s | 1.488 s | 2.18× |
| Write new Rust code | 4.270 s | 4.210 s | 1.01× |
| Seeded Python generation | 4.155 s | 4.024 s | 1.03× |
| Request a file | 0.404 s | 0.293 s | 1.38× |
| Stop string inside a copied block | 1.253 s | 0.556 s | 2.25× |

All six response comparisons matched. Copying six functions required 21 decoding passes instead of 108. New Rust code used 127 passes in both modes. Small timing differences on the latter are within run-to-run variation. This benchmark checks output agreement, not whether an arbitrary generated program passes its tests.

## Neural proposals

A separate Q8_0 MTP checkpoint adds a one-layer predictor. It receives the latest target hidden vector and the next token. Its attention KV is rebuilt from the target on verification and restored with the accepted prefix. The response still uses target scores, including for seeded sampling. The packed rollback example also checks that the next three draft tokens match after a correction.

On a quiet 2,048-row server with 144 resident experts per layer and a 512 MiB prefix cache, a sweep over one through four guesses favored two on each of three prompts. The table shows generated tok/s after the first token. The 96-token cap, warmed prompt, greedy sampler and running server were held fixed. Each column ran once in order, so expert residency and temperatures can change. Source lookup was disabled to isolate the prediction layer. The control had the MTP weights loaded but made no guesses.

| Prompt | Control | One | Two | Three | Four |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust merge routine, 23 tokens | 33.5 | 40.7 | 42.6 | 39.6 | 36.3 |
| Python report, 41 tokens | 29.3 | 39.3 | 44.0 | 43.5 | 39.6 |
| Rust parser, 3,940 tokens | 26.1 | 36.3 | 39.5 | 37.4 | 32.8 |

All depths returned identical messages on these prompts. To compare on your system run `python3 tools/compare.py --no-lookup --mtp-depth 2` with MTP loaded. The public suite also covers sampling and tools. One eight-client read and resume check took 6.67 seconds with source lookup alone and 7.01 seconds with both predictors. All 16 answers were correct. More concurrent work leaves less room for useful guesses, so the single-client gains do not predict multi-client throughput.

## Diagnosing bottlenecks

`cargo run --release --example bandwidth` measures copies and decode kernels on synthetic data. Reported GB/s counts weight bytes once per dispatch. Repeated inputs can hit GPU caches, so these numbers can exceed physical memory bandwidth. On the development host, moving the two MXFP4 matrices separately reached 23.7 GB/s. Moving them as a contiguous pair reached 26.2 GB/s. The loader now places the matrices next to one another in pinned RAM and combines consecutive misses where both addresses are contiguous. This preserves weight values.

The following environment variables enable diagnostics on standard error. Use each separately with a short replay. Instrumentation affects performance.

- `MOEON_TRACE=1` records coarse [HIP event timings](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/event_management.html) in microseconds on the compute stream. The wait for experts counts only time still exposed after overlap. The pace interval can include deliberate thermal pauses.
- `MOEON_PROFILE_MIN=512` synchronizes each dispatch for batches with at least 512 rows. This changes CPU and transfer overlap.
- `MOEON_ACTIVATIONS=1` counts nonzero values in groups of 32 entering the routed down projection on the vector path. Grouped matrix tiles are excluded. In one decode sweep 16% of values were active, yet about 97% of groups contained an active value. Skipping entire quantization blocks would save very little on this workload.

## Small batches

For short packed passes a single kernel dispatch now covers all six recurrent projections. Another dispatch keeps the filter history in registers and normalizes queries and keys. MXFP4 vector kernels unpack four magnitudes at a time with the RDNA permutation instruction. All E2M1 levels are represented exactly and products still accumulate in float. On a synthetic 30-job replay, the two expert projections took 96 and 70 µs before this unpacking change and 67 and 44 µs after. Those are repeated VRAM accesses to the same matrices.

In a short instrumented comparison on the Rust and Python prompts, three-row target passes spent a median of 8.55 → 6.20 ms in recurrent layers and 9.23 → 6.73 ms in the routed feed-forward step. Use these timings to identify expensive kernels. Event overhead, transfers hidden behind compute and thermal pacing all affect end-to-end speed.

Greedy decoding can return just the best ordinary text token and the supported control logits to the host. This reduces a 262,144-float download to 66 floats per row. Prompt checkpoints retain complete logits for other sampling settings. Tool name constraints and non-greedy sampling use dense scores. The verification example compares four selection masks on each of ten real rows and checks full-logit agreement between optimized and reference vector execution.

## VRAM use

The largest two working buffers serve different purposes at different points in each layer. Recurrent filtering, sparse attention and expert processing run in sequence. Attention and expert jobs run in stripes small enough to reuse the recurrent buffers. Only a single 3,264-byte embedding row per token must cross PCIe, so the 816 MiB input embedding table stays in mapped host RAM. The output table is still on the GPU. The staging buffer reserves space for at most 512 minus the resident expert count.

With 144 hot experts per layer, a 2,048-row workspace and MTP enabled, free VRAM just after loading rose from **1.61 to 3.31 GiB**. This figure precedes conversation state, prefix snapshots and speculation undo records. Saving memory helps only when the freed space is put to work.

## Selecting an MTP depth

In a diagnostic replay, one 48-token stream reached 48–49 tok/s with the neural predictor and 38–39 without it. With four concurrent streams, depth zero reached 77–79 tok/s combined and depth one reached 72. At eight streams the same choices gave 79–86 and 66. All of these short tests used quiet mode and stream timestamps, with the first 32,768 vocabulary rows in an experimental draft search. A second check on longer answers showed no consistent advantage to limiting draft vocabulary, so the server keeps the full vocabulary.

Extra draft tokens also need expert weights. The eight-stream run copied about 1.0–1.1 GB of missing weights per target pass without MTP. With depth one it copied 1.6 GB. Switching off MTP for busy batches saves some verification work and keeps the separate source lookup path available. The [request options](agents.md) let you override the default.

This revision raised the prompt batch limit to 8,192 rows. [Larger batches](#prompt-batch-size) are now available. The engine now places expert jobs directly into their output slots with a counting pass and samples temperature between expensive operations on large batches. Try 2048 first. Larger workspaces take VRAM away from hot experts and did little for the 16K prompt.

## Packing the Q8 projections

For a long prompt the Q8 projection kernel reads each matrix many times. Most of the work used to include unpacking the same bytes and reading operands from distant rows. The new path packs both operands once into adjacent 16 × 16 half-precision tiles, then multiplies them with RDNA 3 wave matrix instructions. Accumulation stays in FP32. Scratch takes up to 122 MiB and the original Q8 weights remain available for decoding. Set `MOEON_DIRECT_TILES=1` to skip this step.

Run `cargo run --release --example panels` with `MOEON_MODEL` set. It checks every output bit against the direct WMMA path, including a partial tile, and reports the median of five device measurements. On the 2,048 × 3,072 × 9,216 test the old kernel took 6.96 ms and the two new tile shapes took 1.78 and 2.03 ms including packing. The 4,096 × 3,072 × 768 case dropped from 1.10 to 0.52 ms. These are isolated projection timings on the RX 7900 XTX. Fewer reads of weights already on the GPU do little to reduce the time spent waiting for cold experts.

## Wave reductions

The wave-wide reduction keeps the XOR partner sequence 16, 8, 4, 2, 1. The first step swaps 16-lane rows and the rest use [RDNA lane permutations](https://llvm.org/doxygen/namespacellvm_1_1AMDGPU_1_1DPP.html). With Clang 21 the last four additions compile to `v_add_f32_dpp` instructions. Run `cargo run --release --example waves` on the GPU to compare all 524,288 lanes against CPU sums, maxima and tie-broken rankings. Timings on a whole request also include transfers, so use the stream trace to see how much time is exposed in each phase.

## Computing while weights move

The transfer stream sends the job list first and records an event. The compute stream can then start all jobs whose weights were already in VRAM. A second event protects jobs that use a new weight. Both the single-row and matrix lists have a ready prefix. Each job still writes to its original token and rank. Moving an expert never changes which rows use matrix arithmetic. Set `MOEON_SERIAL_EXPERTS=1` to wait for all transfers before starting the expert kernels.

On two quiet-mode replays with tracing enabled, the median wait in a 2,048-row pass fell from 301 to 110 ms. The two runs used the same prompts, 144 experts per layer in VRAM, a 512 MiB cache, MTP and 128-token answer caps. These are single runs. They include deliberate thermal pauses.

| Measurement | Wait for all | Start resident jobs early |
| --- | ---: | ---: |
| 1,058-token code, first token | 1.53 s | 1.40 s |
| 4,096-token prompt, first token | 3.90 s | 3.50 s |
| 16,360-token prompt, first token | 16.07 s | 14.36 s |
| Eight clients, combined including prefill | 51.7 tok/s | 57.8 tok/s |

All fourteen single-client responses matched and the eight instruction and tool checks passed in both runs. The eight-client measurement counts tokens and elapsed time.

## Router scores

Each wave can compute a 4 × 4 block of token and expert scores. Four tokens share each weight and each input is reused across four experts. The router stays in FP32, with the original 96 multiply-adds per lane followed by the same ordered reduction. Run `cargo run --release --example router` with `MOEON_MODEL` set. On the 2,048-row measurement, the median gate projection took 890 µs compared with 1,925 µs on the previous eight-token kernel. All logits matched the FP32 matrix-vector kernel bit for bit from one to 2,048 rows in the example. The optimized dispatch starts at eight inputs.

## Loader memory

On Linux the loader releases its view of consumed GGUF pages after each block. This lets the kernel reclaim the page cache as mapped expert banks grow. In one launch, resident process memory reached at least 87.6 GiB while loading the two shards. After the change, the process high-water mark was 51.4 GiB. Most of the difference is reclaimable file-backed data. These are Linux RSS figures, separate from VRAM and from free disk space. No files are modified or removed.

## Quiet transfers

In quiet mode, a small kernel reads the job list and the host checks for transfer completion between short sleeps while the GPU works on resident experts. This avoids two cross-stream waits per routed block. The ordinary path still uses HIP events.

On the same 16,360-token input, time to the first streamed delta fell from 33.04 to 13.78 seconds with CPU and GPU pacing active. These are single cold samples at 128 and 48 output tokens respectively. All eight instruction and tool checks passed after the change. During the complete session an external sampler observed peaks of 68°C across the GPU sensors, 62°C on the CPU and 934 RPM on the GPU fan.


## Repeatable HTTP measurements

Start a fresh server for each configuration. Use the same `--run` and check for zero cache hits on the long prompts. To run a quick check followed by a longer measurement, choose different run IDs. Add `--require-cold` to fail on a cache hit. The two log lengths use distinct fixed-width markers so the longer one can no longer pick up a checkpoint from the shorter one.

```sh
python3 tools/replay.py --cases short code clients --clients 2 --tokens 32 --run 60614813
python3 tools/replay.py --rounds 3 --run 60614814 --tokens 128 --require-cold > replay.json
```

For a speed change, collect two reports with the same client and options. Restart the server with the other binary and identical settings between the two replay commands. Keep the same run ID so the prompts match.

```sh
mkdir -p results
python3 tools/replay.py --require-cold --rounds 3 --run 70639210 --pause 4 > results/before.json
# Restart the server with the candidate build here.
python3 tools/replay.py --require-cold --rounds 3 --run 70639210 --pause 4 > results/after.json
python3 tools/compare_replays.py results/before.json results/after.json
```

The [comparison](../tools/compare_replays.py) checks the initial model, precision profile, context and slot counts. It pairs each round by case and client. It rejects missing requests, cache hits, different token counts or finish reasons, and changes to any of three digests covering the request body, combined output and visible answer. A mismatch in concurrent runs can come from different scheduling. Investigate it with a fixed replay. Matching streamed text still leaves the [bitwise score and draft checks](optimizations.md#between-optimizations) to run.

To measure ten minutes of continuous demand, run the following command on a fresh server. Each burst starts eight requests together and waits for every stream to finish. The next burst starts without a deliberate pause.

```sh
python3 tools/replay.py --duration-s 600 --clients 8 --tokens 128 --run 70639210 --require-cold > sustained.json
```

`--duration-s` selects only the `clients` case. It stops submitting bursts at the deadline and lets the last one finish. The `sustained.combined_tps` field divides actual generated tokens by the full elapsed time, including prompt processing, cooling, synchronization and stats requests. The median of the individual bursts can differ from this rate.

This client uses Python's standard library. The synthetic prompts match the *lengths* of the earlier development tests. Their content differs. It checks token counts against the NemoChonk tokenizer and records the SHA-256 digest of each streamed response without saving the text. Digest comparisons require the same prompt, reasoning effort and output limit. The benchmark never runs generated code.

Each measurement includes a `usage` object with the worker limits, CPU row budgets and expert slot counts at the end of the run. The client subtracts idle server readings before and after the entire request or burst to report process CPU seconds and expert bytes transferred. These totals include prompt processing and generation across all lanes. CPU time also includes server work such as tokenization and HTTP handling. Run against an otherwise idle server. A missing or decreasing counter produces `null` for that measurement and its case median.

The AM4 counter check used `python3 tools/replay.py --rounds 2 --tokens 128 --clients 8 --run 70639210 --pause 4 --require-cold`. The two rounds covered ten measurements and 24 responses. In every interval `expert_bytes` matched `traffic.pairs_copied` times 3,342,336, a total of 233.1 GiB. The two eight-client bursts used a median 19.41 CPU seconds across server threads over 3.82 seconds of wall time.

| Case | Input tokens | Work |
| --- | ---: | --- |
| `short` | 44 | Explain a cache miss and write code |
| `code` | 1,058 | Process Rust declarations and begin a response |
| `4k` | 4,096 | Parse a job log, aggregate rows and write a test |
| `16k` | 16,360 | Repeat with a longer log |
| `clients` | Varies | Up to eight independent programming tasks released together |

The code test asks for one token. The short and log tests use low reasoning effort. For the other cases reasoning is off. `first_ms` includes the queue, prompt processing and time until the first text or reasoning delta arrives. `visible_ms` measures first answer text, which can be absent at the token cap. Decode speed excludes the first token. `combined_tps` divides all generated tokens by the wall time from the first request to the last completion, including input and cooling. `last_start_ms` reports how long it took every client to start receiving output.

Use `--mtp-depth 0 --no-lookup` for target-only decoding on the same loaded model. Use `--base http://127.0.0.1:18181` to change ports. The output includes all per-request samples, medians, cache counts, transfer counters and thermal pauses. Temperature and fan peaks are cumulative for the server process.


If the cap only allows a control token, the client reports null for the missing first delta. Medians use observed deltas only.

### Example from the public client

Run `60614814` used 64 output tokens, a two-second gap between cases and one round after an earlier test on the same server. All prompts were uncached. The RX 7900 XTX used 144 resident experts per routed layer, a local frequency profile, MTP, a 2,048-token batch limit, a 512 MiB prefix cache and `MOEON_QUIET=1`. The host was a Ryzen 7 5700X with 96 GiB DDR4-3200.

| Case | First delta | Prompt tok/s | Decode tok/s |
| --- | ---: | ---: | ---: |
| 44 tokens | 474 ms | 101 | 37.1 |
| 1,058 tokens | 1,185 ms | 893 | — |
| 4,096 tokens | 3,443 ms | 1,217 | 38.9 |
| 16,360 tokens | 14,245 ms | 1,155 | 34.0 |

The 44-token and two log prompts only emitted reasoning within this cap. The eight concurrent requests each received answer text within 1.12 seconds. Together they generated 512 tokens in 9.50 seconds, or 53.9 tok/s including input processing.

## Keeping some routes on the CPU

For an opt-in hybrid run use `MOEON_CPU_WORKERS=4 MOEON_CPU_SHARE=35` when starting the server. An x86-64 CPU with AVX2, FMA and F16C is required for these workers. With the variable unset all experts run on the GPU. Use `cargo run -p moeon-router --release --example host -- 4` to check the CPU path separately.

The first implementation covered batches up to 512 tokens. [Medium prompts](#cold-experts-in-medium-prompts) now use this path through 2,048 tokens. At 64 or more tokens, the scheduler limits this work to 64 CPU jobs per layer and keeps repeated experts in GPU matrix tiles. The percentage is a target fraction of distinct misses. A job that joins the persistent GPU cache still goes to VRAM. A CPU job sends a 768-element activation vector each way instead of transferring both weight matrices. The GPU runs the resident experts and receives the other cold weights at the same time. Both paths fill the original token and rank positions before the weighted sum. The server counts completed assignments under `traffic.cpu_jobs` in `/stats`.

The AVX2 implementation reads the original MXFP4 packets. Its float reduction order and activation math can change a close token decision. Treat this as a separate numerical configuration. In a synthetic product test the relative L2 error against the CPU reference was below 0.000002.

In two quiet runs with four workers and a 35% target, doing CPU work while the remaining weights were in transit helped most at eight clients. The second version also includes the matrix tiling change below. Both used the same local expert profile, MTP, 144 experts per layer in VRAM, a 512 MiB cache, 2,048 input rows per pass and an answer cap of 128. No prompts were cached in the timed suite.

| Development replay | CPU after transfer | CPU during transfer |
| --- | ---: | ---: |
| Short reply, decode tok/s | 43.8 | 46.6 |
| 4,096 tokens, first delta | 3.30 s | 3.21 s |
| 16,360 tokens, first delta | 13.74 s | 13.40 s |
| Eight clients, combined tok/s including input | 62.3 | 74.1 |

These are single observations. Fourteen single-client responses matched between runs, including tool arguments and reasoning. The eight-client result measures throughput.

A later experiment raised the token threshold from 16 to 63, changed the worker count from four to six and raised the share from 35% to 45%. In quiet mode with 4,096 rows per pass and 144 resident experts per layer, the 44-token request started in 353 ms versus 479 ms. The 4,096-token request went from 2.45 to 2.60 s and the 16,360-token request from 11.11 to 11.64 s. The eight-client result rose from 75.3 to 78.0 tok/s. All 14 individual responses matched. This comparison combines the changes and includes pacing, so it cannot isolate any one setting.

Extending CPU eligibility to short tiled prompts helped in a subsequent trial. Four one-call fixtures with 85 to 113 fresh tokens waited 0.70, 0.92, 1.03 and 0.75 seconds for their first complete tool call. A previous run restricted CPU work to 63 tokens and took 0.87, 1.13, 1.28 and 0.94 seconds. The runs also used different wait strategies, and tracing was on for the second build. The two sets of 14 single-client outputs matched. The runs measure all these changes together.

## Sharing MXFP4 tiles

Up to 32 rows assigned to one expert share a decoded weight tile. The first projection writes panels of 16 features at a time for the second projection. Each activation rounds to FP32 before being converted to a half operand, matching the original two kernels. Without the explicit FP32 step the compiler sometimes emitted a fused multiply with an FP16 output and changed the result.

`cargo run --release --example experts` checks the final outputs bit for bit against the previous 16-row WMMA implementation. It uses 48 real experts, nonzero offsets and permuted output positions. In one run, the combined projections on groups of 32 went from 1,105 to 500 µs. A mixture of group sizes took 409 µs compared with 547 µs. These timings exclude weight transfers.

## Finding sparse attention keys

Each long-context attention layer chooses 2,048 positions for every query. For a contiguous run of four queries in one conversation, a wave reuses each historical index key. The score for each head keeps its FP32 multiply-add order. Selection uses eight histograms per workgroup and a parallel prefix sum to locate the cutoff and assign the final positions.

Run `cargo run --release --example index` on an idle GPU. This example compares scores and the **ordered** positions to the original kernels. It independently checks bounds, uniqueness and that no excluded score beats a selected one. All ten synthetic cases matched, including a partial tile crossing 2,048 positions, a row of ties and a single query with 131,072 positions. These are isolated index tests.

| Queries × positions | Score time before → after | Selection time before → after |
| --- | ---: | ---: |
| 1 × 16,384 | 16 → 16 µs | 134 → 59 µs |
| 509 × 4,096 | 680 → 499 µs | 233 → 102 µs |
| 128 × 32,768 | 2,021 → 1,176 µs | 293 → 278 µs |

The dispatch retains the original score kernel for fewer than four queries and for packed conversations.

## Build a local expert profile

You can measure which experts your workload uses and load the most frequent ones into VRAM on the next launch. Run a few representative conversations, then stop the server with Ctrl-C after requests finish.

```sh
moeon serve nemochonk --profile-out agents.eprof
# After Ctrl-C
MOEON_EXPERT_PROFILE=agents.eprof moeon serve nemochonk
```

Choose a new filename in an existing directory. On a clean shutdown after at least one target pass, the server writes a new file without overwriting an existing one. The profile stores a sample count and a 28 × 512 array of aggregate expert counts. It excludes text, token IDs and request order. Keep it private since the distribution describes the workload.

Each evaluated target row adds ten counts to every routed layer. This includes fresh prompt rows and speculative inputs, even if a proposal is later rejected. Cached rows add nothing. A long document can dominate a short conversation, so include typical tool results and output lengths. Use separate prompts when checking whether the profile helps. The running cache continues adapting either way.

## Loading several weight packets per wave

The Q8_0 vector kernel processes four independent 128-element stripes in the inner loop when the width is a multiple of 512. The 768-wide expert projection consumes three sets of packets and the 4,096-wide projection consumes four at a time. This gives the compiler more loads that it can issue ahead of the arithmetic while preserving each accumulator's evaluation order.

Run `cargo run --release --example stripe` and `cargo run --release --example vectors` to check the vector kernels against the scalar-in-token implementation. On a three-token batch the packed Q8_0 projection of the first 65,536 vocabulary rows fell from 356 µs to 299 µs in the development sweep. Moving scales into a separate array had little additional effect and would have required another layout.

Two full-model runs used the local histogram, MTP, four CPU workers, 35% CPU share, 4,096 rows per pass, 144 experts per layer, a 512 MiB cache, 128-token answer caps and quiet mode. The measurements below are single observations. Fourteen single-client responses matched, including reasoning and tool arguments.

| Measurement | Before | After |
| --- | ---: | ---: |
| 1,058-token first delta | 1.350 s | 1.286 s |
| 4,096-token first delta | 2.606 s | 2.447 s |
| 16,360-token first delta | 11.760 s | 11.110 s |
| Short decode | 45.8 tok/s | 50.6 tok/s |
| 4,096-token decode | 42.1 tok/s | 47.5 tok/s |
| 16,360-token decode | 32.9 tok/s | 38.0 tok/s |
| Eight clients combined, including input | 71.5 tok/s | 75.3 tok/s |

## Agent workflows and long inputs

A quiet run used 2,048 input rows per pass, 144 experts per layer in VRAM, a local route histogram, 768 MiB of prefix storage, four CPU workers at 35% and the Q8_0 draft. The context limit was 65,536 tokens.

```sh
python3 tools/workflow.py --clients 2 --rows 32 --marker 719063
python3 tools/context.py --marker 719079
```

The two simulated edit and retry sessions finished all 12 turns correctly in 7.16 seconds. Exact prefix hits served 82.3% of the input tokens over those turns. The [client guide](agents.md#client-and-workflow-checks) describes the fixtures and separate checks with real clients.

The context check asks for a six-digit approval code inserted 5% of the way through a synthetic log. It changes the prompt and the code each time, checks the actual token count, and requires the exact answer. Use `--percent` to move the code. Each request below had zero cached tokens and generated three tokens.

| Fresh tokens | First visible text | Input tok/s | Thermal pauses | Exact answer |
| ---: | ---: | ---: | ---: | :---: |
| 8,192 | 6.133 s | 1,336 | 1.58 s | yes |
| 32,768 | 27.349 s | 1,198 | 8.40 s | yes |
| 64,512 | 60.957 s | 1,058 | 21.71 s | yes |

These are single observations of retrieval with one active sequence. They do not measure reasoning quality or the number of long conversations that can run together. Pauses cover the entire request and are already included in the observed timings. The server sampled a 75 °C peak junction temperature, 70 °C memory and 833 RPM peak fan speed across this session.

## Checkpoints inside prefill

The server can capture one intermediate state per conversation while processing an input batch. A checkpoint stores the rolling convolution inputs, the recurrent matrices and the last hidden vector for MTP. It shares the completed attention pages with the active conversation. Appending to a shared partial page makes a private copy first.

A complete tool catalog is a good place to branch. In a long prompt with no nearby boundary, the server also records a page before the final 128 tokens. A changed last line can reuse that earlier prefix. A cache entry with no logits needs at least one fresh token. On an exact repeat the search skips such entries and looks for a shorter usable prefix. A new copy with logits can replace an old one without them.

The byte budget charges each shared page once, even across several branches. Each checkpoint still needs its own recurrent state of about 30 MiB. The budget limits cache storage and excludes active requests. Check `prefix_captures`, `prefix_hits` and `prefix_cache_bytes` in `/stats`. Use a fresh server for each benchmark.

```sh
# Run the GPU example before starting the server.
cargo run --release --example checkpoints
# With the server running, use these HTTP tests.
python3 tools/context.py --lengths 4096 8192 --marker 809312 --edit
python3 tools/context.py --lengths 32768 --marker 809315 --edit
```

The example checks partial and complete pages, different positions in two packed conversations, the 2,048-token attention transition and invalid offsets. The final logits of each packed input matched a pass without a checkpoint bit for bit. Short inputs and longer FP32 reference inputs also matched an independent run stopped at the checkpoint, including the logits after a correction and the next three MTP predictions. For long tiled inputs a split can select different matrix kernels, so the example only requires finite scores on the new branch and exact scores on the original branch.

The HTTP test asks for the same six digits in a different format after editing only the last line. It requires both a correct response and a cache hit. These are individual runs in quiet mode with the same settings as the previous section.

| Original input | First visible text | Reused tokens | New tokens in edited input | First visible text after edit |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3.452 s | 3,840 | 258 | 0.814 s |
| 8,192 | 6.825 s | 7,936 | 258 | 0.826 s |
| 32,768 | 29.486 s | 32,512 | 258 | 0.861 s |

In the first 32K test, counting shared pages once per snapshot evicted the checkpoint from a 768 MiB cache. The edited prompt then took 30.538 seconds to first visible text. Counting the shared allocations once let the checkpoint survive within the same budget. The two shorter trials predate the change to byte accounting.

The two-client workflow still passed all 12 turns. It took 62 model passes instead of 63. Its 7.31 and 7.79 second runs were slower than the earlier 7.16 seconds, so the main benefit here is the ability to reuse a partial prompt after an edit.

## Shorter draft searches

Set `MOEON_MTP_VOCAB=65536` when loading the Q8_0 draft head to try a shorter search. Valid widths are positive multiples of 1,024 up to the default 262,144. The draft scores that many rows from the beginning of the vocabulary. The target still scores all 262,144 rows and applies its own sampling and tool rules. A rare identifier or a less common language may reduce the acceptance rate. Set the variable only on the server process. The selected width appears as `mtp_vocab` in `/stats`.

Two runs used quiet mode, a 4,096-token batch, 144 experts per layer in VRAM, a local histogram, four CPU workers at 35%, 512 MiB of cache, MTP and 128-token output caps. Both had stream timing enabled to attribute draft costs. The second version also uses the optimized single-row Q8 kernel in the prediction layer. A single-client draft pass usually proposes two tokens. Both timings include tracing overhead.

| Measurement | Full draft vocabulary | 65,536 draft rows |
| --- | ---: | ---: |
| Median vocabulary time per draft pass | 2.20 ms | 0.51 ms |
| Median time per draft pass | 3.6 ms | 1.7 ms |
| Short decode | 44.8 tok/s | 47.1 tok/s |
| Decode after 4,096 tokens | 39.4 tok/s | 41.7 tok/s |
| Decode after 16,360 tokens | 33.1 tok/s | 36.5 tok/s |
| Eight clients combined | 70.4 tok/s | 70.8 tok/s |

All fourteen single-client responses matched, including reasoning and tool arguments. Shortening a draft search does not reduce prefill work. The wait for the first token at 16K moved from 13.79 to 14.53 seconds in these individual runs. The eight-client case disables MTP automatically.

With a draft head loaded, run `cargo run --release --example draft_vocab` to check two lanes at 24 fixed steps in a repeated Rust fixture. The example tests the width bounds, the range of each prediction and the identity of winners still in the search window. The 131,072, 65,536 and 32,768 searches reproduced all 48 two-token proposals in this small example, while 16,384 reproduced 43. The median for a two-lane proposal fell from 3.16 ms to 1.71 ms at 65,536. This example checks draft behavior. Use `python3 tools/compare.py --tokens 128 --rounds 1` against the server to check actual answers. All six cases matched direct decoding at 65,536 on this machine.

## Sharing the input to two Q8 rows

A wave can reuse the same four input floats for two output rows. Each result keeps the original lane assignment and floating-point reduction order. A shorter unroll for wider batches limits register pressure. The dispatcher uses the previous kernel on shapes where it measured faster, including a one-token vocabulary projection.

Run `cargo run --release --example stripe`. It compares all output bits on four real weight slices at ten batch sizes, including incomplete groups of eight. In one run all 40 checks passed. The times below cover 65,536 rows of the vocabulary matrix on the RX 7900 XTX.

| Input rows | Previous packed | Paired |
| ---: | ---: | ---: |
| 1 | 274 µs | 286 µs |
| 3 | 304 µs | 291 µs |
| 6 | 660 µs | 436 µs |
| 8 | 812 µs | 541 µs |
| 11 | 1,432 µs | 1,130 µs |

With the shorter draft search, the 14 single-client replies matched the previous development run. Eight clients together generated 1,024 tokens in 13.39 seconds including prompt processing. Stream tracing was disabled for this run, so the end-to-end change also includes lower measurement overhead.

## Reading the next recurrent inputs early

In the initial optimization one wave maintained each row of the gated delta state. It fetched projections, decay factors and gates for two consecutive positions together and applied both updates in their original order. An odd tail uses only the first position. Each update still supports an independent recurrent checkpoint.

Run `cargo run --release --example recurrence` to check the output, final state and optional interior snapshot against the single-position loop. All ten synthetic cases matched bit for bit. The medians for this kernel alone at 128, 512, 2,048 and 4,096 positions changed from 246, 1,059, 3,770 and 7,357 µs to 210, 820, 2,445 and 3,635 µs respectively. In this version fewer than eight inputs used the simpler loop. The [current kernels](#two-recurrent-state-rows-per-wave) advance two rows per wave.

## Streaming while reading another prompt

The scheduler can pause a long prefill after a complete model layer to run other conversations. The suspended request keeps its residual streams and any pending recurrent checkpoints. Each time it resumes, moeon restores the token, sequence and page tables. The same expert weights and cache policy serve both requests. Only one batch executes on the GPU at a time.

```sh
python3 tools/interleave.py --marker 441309 --length 8192 --tokens 128
python3 tools/interleave.py --marker 441317 --length 8192 --tokens 128 --long-first
```

The first command starts the long read on the first text event of a coding reply. The second waits for admission of the long read and then sends the coding request. Both use a synthetic approval code for the long request. This client reports gaps between text events, so the numbers include transport jitter and the effects of speculative bursts.

To measure a large append to an existing conversation, start an idle server with at least two slots, `--context 262144` and `--cache-mib 4096`. Run `python3 tools/interleave.py --marker 724381 --history 131072 --length 147456 --tokens 384 --long-first`. The client checks the approval code before and after the append and requires reuse through the last page checkpoint. The separate `history` timing covers the cold read. Choose a fresh marker when repeating the test on the same server.

| Test | First coding text | Largest coding gap | Coding reply total | Long read total |
| --- | ---: | ---: | ---: | ---: |
| Coding first, earlier scheduler | 257 ms | 2,988 ms | 8.89 s | 5.82 s |
| Coding first, layer scheduling | 260 ms | 171 ms | 5.52 s | 8.43 s |
| Long read first, layer scheduling | 267 ms | 171 ms | 5.32 s | 8.52 s |

These observations used one 7900 XTX, quiet mode, a 4,096-token batch, 144 experts per layer, a local profile, 512 MiB of cache, four CPU workers at 35% and MTP with a 65,536-row draft search. The first two runs used the same prompts and returned identical text hashes. The newer build also included the recurrent input change. The long read spent more time waiting for the coding stream, while both requests finished a little sooner overall. In a separate check two agents completed all 12 edit and retry turns correctly in 9.52 seconds alongside a 16,384-token read. The read returned the correct digits in 18.16 seconds to first visible text.

Use `MOEON_INTERLEAVE=0` at server startup for the ordinary packed scheduler. Layer scheduling needs at least two slots, a batch of at least 512 and enough free VRAM for the second working set. Timing traces and activation diagnostics keep passes uninterrupted. The real-weight checkpoint example also runs four intervening verifications and confirms that the resumed output matches an uninterrupted pass.

## Making room for conversation history

Each of the 28 routed layers keeps its frequently used experts in allocations of up to five expert pairs. When an attention page, recurrent state or interior checkpoint needs memory, the server releases these allocations in rotation. It can stop partway through a round and resume at the next layer for another loan. The 128-pair transfer buffer stays in place. The immutable weights stay in system RAM. When space becomes available, the server restores the original allocation sizes in reverse order. New slots fill from later requests. A margin between shrinking and growing keeps the cache from changing size on every token.

`--hot` sets the initial average number of permanent slots per routed layer. A histogram can distribute that budget unevenly. Start with a value that fits at load time. In `/health`, `configured_experts` is the initial total and `vram_experts` is the current permanent total. In `/stats`, `resident_limit` is the current average rounded down and `workspace_experts` counts [temporary slots](#using-idle-prefill-memory-for-decoding) separately. All four numbers describe capacity, including empty slots. To measure reuse, divide the change in `traffic.resident` by the change in `traffic.routed` across a request.

```sh
cargo run --release --example capacity
python3 tools/context.py --lengths 32768 --marker 809315 --edit
```

With a draft model and 146 slots per layer on average, the capacity check first requested 1 MiB and gave up at most five slots in total. After two more requests for space it reached 140 slots per layer, then restored all 146. A second cycle went down to 131. For requests of 512 and 1,280 MiB the driver reported 514 and 1,282 MiB reclaimed. The earlier whole-round implementation reclaimed 540 and 1,404 MiB. Every next-token score matched the original for the same 245-token prefix and 1,024-token continuation, both with fewer experts and after restoring the full capacity.

A separate test replayed eight fixed source files in one process with a 16,384-row limit, 174 initial slots per layer, the tuned CPU settings and the same expert histogram before each trial. After a series of requests for up to 1,050 MiB of extra space, partial rounds kept 4,550 permanent slots against 4,520 for whole rounds. Both could borrow 538 more during decode. With 128 input and 128 continuation tokens per file, the two partial-round runs delivered 258.9 and 258.2 tok/s including prefill. The two whole-round runs in between delivered 257.0 and 257.8 tok/s. The change saved 131 pair transfers and 182 CPU jobs during decode. All 1,024 top text IDs matched despite differences in scores.

This is mainly a capacity improvement. An earlier HTTP screen of partial releases against the [packed index build](#http-comparison-through-the-packed-index) gave 4,186 and 4,316 tok/s for 4K and 16K prefill, 140.3 and 133.5 tok/s for generation, and 245.7 tok/s across eight clients. One of the six prompt responses and eleven of the 24 concurrent responses changed with mixed CPU/GPU placement. The fixed replay did not reproduce the lower concurrent rate.

For the edit check the server started with 165 slots per layer, a 4,096-token batch, a 512 MiB prefix cache and the same CPU and draft settings as the streaming test. The request followed a mix of short, concurrent and long coding requests. The earlier attempt skipped the interior snapshot under memory pressure. It needed 28.67 seconds to reread the edited prompt. With space reserved at the checkpoint the per-layer limit went from 155 to 150 and back to 155. The first read took 33.15 seconds in quiet mode. The edit reused 32,512 tokens, processed 258 new tokens and returned the correct revised answer in 0.83 seconds to first visible text.

Adding more slots alone gave mixed throughput results. The default stays at 144. The benefit here is that a burst of new context can keep its checkpoints without restarting the server or permanently reducing the expert cache.

## Projecting larger groups of tokens per expert

A prompt can route hundreds of tokens to one expert and very few to another. For the larger groups the up projection now writes two 32-row halves of one activation panel. The down projection can reuse a decoded weight across 64 inputs. Smaller groups can still use the existing 32-row kernel. Every reduction retains the original expert ranking.

`cargo run --release --example wide` exercises both projections on 144 real MXFP4 experts with synthetic inputs. The final case includes every group width from one to 64 and longer runs up to 1,350. In one run all seven sizes matched bit for bit.

| Rows per expert | Previous panel | Wider panel |
| ---: | ---: | ---: |
| 12 | 1.58 ms | 1.79 ms |
| 32 | 2.54 ms | 2.20 ms |
| 48 | 4.06 ms | 2.73 ms |
| 64 | 4.40 ms | 3.15 ms |
| 128 | 8.58 ms | 6.88 ms |
| Mixed | 7.90 ms | 6.71 ms |

This measures the two projection kernels together with GPU-resident weights. The timing excludes transfers, routing, attention and the rest of the model. The server selects the old kernel for stripes averaging at most 16 rows per group when every group fits into 32 rows.

The same 128-token cap and 4,096-token server batch gave 2.37 seconds to first token on 4,096 fresh tokens and 11.02 seconds on 16,360. Before the wider panels these were 2.39 and 10.76 seconds. All 14 single-client outputs and reasoning hashes matched. Those differences in first-token time are small enough that the microbenchmark alone is better evidence for the kernel change. Wall-clock time includes cooling pauses.

## Prompt batch size

`--batch` controls how many fresh tokens can share a target pass. It can go up to 16,384. A larger batch can reduce repeated weight transfers during a long read. It also permanently reserves more GPU scratch space. For 16,384 rows try `--hot 130` on a free 24 GiB GPU with the Q8_0 draft. The quiet path splits long attention calculations into smaller dispatches so the monitor can check temperatures between them.

| Batch | Slots per layer | 16,360 fresh tokens | 32,768 fresh tokens | Edit of the 32k prompt |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 144 | 11.00 s | 30.75 s | 0.69 s |
| 16,384 | 130 | 10.08 s | 23.18 s | 0.99 s |

The 16k column measures first token with the external chat client. The last two columns measure first visible text with `tools/context.py --lengths 32768 --marker 809315 --edit`. Both edits reused 32,512 tokens and produced the correct revised answer. The 16,384-row run included timing events and used less expert memory. These are individual runs in quiet mode. Cooling pauses for the two 32k reads and edits totaled 15.04 and 8.59 seconds respectively, so the apparent gain does not all come from batch size. Large batches can change the rounding of a continuation. Here all 14 single-client output hashes, including reasoning, matched between the 8k and 16k runs. The 16k prompt's reasoning hash differed from the 4,096-row run.

When a short request must interrupt a large read, keep tracing off and leave room for the suspended streams. For mixed coding work start at 4,096, then measure your own largest inputs and concurrent stream gaps.

## Switching between conversations

By default, an evicted GPU checkpoint is discarded. Set `MOEON_HOST_CACHE_MIB` to give the server a second budget in pinned system RAM. This holds up to 64 checkpoints for the lifetime of the process. It also accepts a single prefix larger than the GPU cache budget. Use a value between 0 and 8,192 MiB, accounting for the memory already used by the model. Zero disables the feature. Setting `--cache-mib 0` disables the GPU tier. Leave both at zero to disable prefix reuse entirely.

Each stored checkpoint includes its recurrent state, the full token key and any saved next-token scores. KV pages are shared between snapshots with a common history. Independent continuations can modify their last page without altering another checkpoint. Matching uses the full token prefix in both tiers. An exact endpoint needs saved scores. A tie favors VRAM. Entries stay in memory and disappear at shutdown.

```sh
cargo run --release --example archive
MOEON_HOST_CACHE_MIB=2048 moeon serve nemochonk --batch 4096 --cache-mib 128
# From another terminal
python3 tools/rotate.py --marker 320771 --require-host
```

The example checks every next-token score after dropping the original GPU pages, restoring a partial page, branching, and restoring again. The 1,009-token state with MTP used 41 MiB. Saving took 18.96 ms including allocation and restoring took 2.31 ms.

The HTTP test cycles through eight unrelated 1,024-token logs with a different six-digit approval code in each. The second pass repeats each prompt. The third changes only its last instruction. The GPU cache was intentionally small to force evictions. For the control, omit `--require-host` and leave `MOEON_HOST_CACHE_MIB` unset.

| Median time to first visible text | 128 MiB GPU cache | Same GPU cache plus 2 GiB RAM |
| --- | ---: | ---: |
| First read | 1,167 ms | 1,224 ms |
| Same prompt | 1,181 ms | 2.9 ms |
| New instruction | 1,195 ms | 607 ms |

The 24 answers were correct in both runs. The GPU-only run had zero hits. The second tier restored eight exact prompts and eight 768-token prefixes. Across all requests, summed turn times fell from 29.63 to 16.17 seconds. The RAM tier used 1,301 MiB at the end. Exact repeats benefit from having saved the prompt scores, while edits need fresh inference. Snapshot writes can add time to a first read, particularly when the conversation will never be revisited.

Check `host_prefix_entries`, `host_prefix_bytes`, `host_prefix_hits` and `host_prefix_stores` in `/stats`. The two tiers have separate byte counts. Total `prefix_hits` includes both. On the same server, two concurrent tool workflows passed all 12 turns in 7.11 seconds with 82.3% of prompt tokens reused.

A separate 16,384-token request exceeded the 128 MiB VRAM budget on its own. Its first read took 11.57 seconds, then the RAM tier restored 16,128 tokens for the edit. The correct revised text appeared after 674 ms.

### Seeded sampling and expert placement

When a request has an explicit integer seed and uses non-greedy sampling, the server now runs that batch's experts on the GPU. It only restores prefixes computed that way. Greedy requests and requests without an explicit seed can still use the CPU workers. A mixed batch follows the seeded request until the next scheduling step.

The reason is reproducibility. Under changing expert placement one speculative run of a Python CSV example took a different continuation from the target-only run with seed 17, temperature 0.6, top-p 0.93 and top-k 40. Repeating the test with GPU expert math matched on six trials with the prompt in VRAM and four after restoring it from system RAM. This narrows one source of rounding differences. Different batch sizes, kernels and checkpoints can still affect a close decision.

With four workers enabled, a mixed-device request ran 3,630 CPU jobs. The next seeded request for the same text bypassed that snapshot and ran zero CPU jobs. A speculative replay restored all 23 prompt tokens from the RAM tier, used zero CPU jobs and returned the identical choice. CPU work resumed for the following unseeded request. The six cases in `python3 tools/compare.py --rounds 2 --tokens 128` then matched across all 24 completions. The client prints a digest of each normalized choice for comparisons between builds.

### Transparent huge page experiment

A test build requested [Linux transparent huge pages](https://www.kernel.org/doc/html/latest/admin-guide/mm/transhuge.html) on aligned anonymous mappings and then [registered the banks with HIP](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.0/reference/hip_runtime_api/modules/memory_management.html). Linux reported 44.37 GiB in anonymous huge pages for this process. All 14 output hashes matched the ordinary allocation run. On a 4,096-row server the 1,058-token first-token measurement changed from 1.324 to 1.334 seconds, 4k from 2.37 to 2.46 seconds and 16k from 11.02 to 11.23 seconds. Eight-client throughput went from 78.0 to 74.8 tokens/s. This single comparison showed no reason to adopt the extra allocation path. No system policy or reserved huge page pool was changed.

### Cold experts in medium prompts

The optional CPU path can process single-use, non-promoted cold experts in batches up to 2,048 rows. The number of CPU workers and the 64-job cap per layer in matrix batches are unchanged. Only the participating inputs are read by the workers. The server stages up to 6 MiB of projected inputs in host memory.

A test alternated between the two paths on a single server, with four workers at 35%, 144 slots per layer, a 4,096-token workspace and the Q8_0 draft. Requests used a fresh marker, a one-token output limit and no prefix hits. A seeded low-temperature request selected GPU-only expert math and a greedy request permitted CPU offload. The table reports median time to process the prompt through the first score. It excludes subsequent decoding.

| Input | Samples per path | GPU only | With CPU workers |
| --- | ---: | ---: | ---: |
| 1,059-token code prompt | 5 | 1,473 ms | 1,357 ms |
| 2,048-token job log | 4 | 1,745 ms | 1,562 ms |

Moving 867–917 singleton routes to the CPU in the first test avoided about 2.7–2.9 GiB of weight traffic per prompt. For the job log 974–987 routes moved. The compare client reports the change in `traffic.cpu_jobs` for each trial. The 14 single-client outputs and reasoning hashes in the broader 128-token benchmark also matched the earlier 512-row cutoff.

### Four features per expert wave

For at least four routes the MXFP4 up projection reads each latent activation once per four output features. The smaller grid still has enough work to keep the GPU busy. Smaller batches and the down projection keep the original wave layout. A version staging the activations in local data share was slower.

`cargo run --release --example vectors` checks both projections against the scalar unpacker on actual weights. All 11 sizes matched bit for bit. Median times for the up projection at 8, 24 and 80 routes changed from 35.7, 100.7 and 302.2 microseconds to 31.4, 80.0 and 247.3. The 14 single-client response and reasoning hashes also matched the preceding build. A quiet run reached 54.4 tokens/s on the short prompt, 49.5 at 4k, 44.7 at 16k and 79.7 aggregate across eight clients. These are one run with a 128-token cap. Temperature pacing and placement also affect the end-to-end times.

### Adjacent GDP projections

The six short-batch projections for recurrent layers now compute two adjacent output features per wave. Input loads are shared. Every matrix has an even number of rows, including the 24 and 72 output gates. A fixed source for each range lets the compiler keep the pointers in registers. Five and six input rows each use a dedicated kernel. Seven uses the guarded eight-row kernel.

All six projections matched independent Q8 matrix-vector calls bit for bit at every batch size from 1 through 16. Run `cargo run --release --example projections` to repeat the check. In a sweep of one through four packets per iteration, the fused projection at three input rows went from 86 to 80 microseconds, at five from 469 to 117 and at eight from 564 to 167. The final binary measured 81, 122 and 218 microseconds respectively in a separate run. One and two rows showed little change.

On the same 128-token quiet suite, all 14 response and reasoning hashes matched. The first token at 4k took 2.23 seconds and the first token at 16k took 10.08 seconds. Eight clients completed 1,024 tokens in 12.40 seconds, or 82.6 tokens/s combined. At this scale weight transfers and the time allowed for cooling have a larger effect than a few microseconds of arithmetic.

### Two tokens can share one expert

When multiple tokens select the same expert, the vector path can unpack each weight once and apply it to both inputs. The planner groups pairs separately in the resident and waiting lists. Every job still carries its original rank. Matrix tiles, CPU jobs and the final weighted sum retain their existing math. Dispatches with fewer than two pairs or multiple activation stripes use the ordinary kernels.

`cargo run --release --example pairs` checks both products on 17 mixtures, including odd pair counts, unpaired rows and fully paired inputs. All outputs were bit-identical to independent vector calls. At 24 jobs with nine matching pairs the up and down projections together fell from 137 to 116 microseconds. At 80 jobs with 34 matching pairs they fell from 443 to 350 microseconds.

The 14 single-client hashes matched the previous build. Time to first token was 2.19 seconds at 4k and 9.87 at 16k. Generation measured 61.0, 50.8 and 46.6 tokens/s on the short, 4k and 16k prompts. The eight-client run measured 84.8 tokens/s. Five of eight concurrent output hashes matched the previous build. Repeating the exact same eight prompts on this build also matched five of eight. These are separate checks of the HTTP service and the arithmetic kernels.

### Bursts of independent agents

Previously the first of eight simultaneous arrivals often started prompt processing alone. Other clients waited 288–299 ms for a second batch. The first client to arrive varied across trials. It could also change which rows landed in matrix tiles versus the remaining vector path.

An idle worker now allows up to 1.5 ms for other ordinary cold prompts to join. If another client already holds a slot while tokenizing, the budget can extend to 5 ms. A full batch can start immediately. A single-slot server, an active worker, an initial priority request or a prefix hit skips this wait. The worker sorts references to the admitted prompts by priority, length and token IDs for the computation. Scheduling still uses the original queue.

Try three identical bursts on a server with `--cache-mib 0` and no RAM cache.

```sh
python3 tools/replay.py --cases clients --run 60614814 --rounds 3 --repeat-input --tokens 128 --pause 2
```

The `agreement` counts compare each client with its first answer, including the reasoning and response digest, finish reason and output length. Without `--repeat-input`, each round gets a different marker as before. Check `cache_hits` before comparing timings. Changing the set of batched requests, the checkpoint, or where the experts run can still change individual tokens.

In a quiet run with four AVX2 workers at 35%, the three bursts above reached a median of 86.2 aggregate tokens/s, with all eight clients receiving an initial delta in 608 ms. The two replays matched 12 of 16 responses. Using only the GPU for arithmetic matched all 16 at 63.1 tokens/s and 785 ms. Both runs processed the prompts from scratch with the same expert profile. The CPU run used the initial 1.5 ms window. Both admitted all eight clients together on all three public replays. The longer allowance for a tokenizer in flight addresses a separate cold-start case.

### Larger prefill projections

For large Q8 projections, eight waves now reuse the same 64 output features across 384 input tokens. Each wave computes 48 by 64 outputs with the existing FP16 inputs and FP32 accumulation order. This layout is used for at least 8,388,608 outputs, a contraction width from 2,048 to 4,096 and a complete set of 64-feature tiles. Smaller projections keep 32 by 32 wave tiles.

`cargo run --release --example panels` now rotates its test order. All six shapes matched the direct WMMA path bit for bit. Including packing, the 4,096 by 3,072 by 9,216 case improved from 63.1 to 73.7 TFLOP/s. The 4,096 by 3,072 by 4,096 case improved from 55.1 to 69.8 TFLOP/s.

A single server run was slightly slower at 4k and 16k. To check the effect in isolation, a test build alternated the previous and new dispatchers on one loaded model. Twelve fresh 4,096-token runs of identical Rust source used GPU arithmetic, the same expert profile, 144 slots per layer and an ABBA order repeated three times. All final logits matched bit for bit. Across six samples per version the median changed from 2,551 to 2,482 ms including cooling, or 1,568 to 1,541 ms excluding recorded pauses. This is a small overall gain because the memory transfers can overlap some of that computation. Temperatures and expert residency changed across the run.

### Keeping CPU choices consistent on fresh prompts

With `MOEON_CPU_WORKERS=4 MOEON_CPU_SHARE=35`, set `MOEON_CPU_STABLE=1` to decide which experts run on the CPU using a separate copy of the initial routing scores. Each fully fresh batch starts from the same profile. Its scores evolve as the tokens arrive. The VRAM cache stays warm and can still lend memory to long conversations. The extra tables contain only integer IDs and scores. Some jobs may run on the CPU even when the real cache holds their weights.

This addresses a specific source of drift. A different residency history could select a different backend for a particular expert and change the FP32 addition order. This option keeps CPU assignment independent of the preceding cold workload for identical fresh batches. A prefix hit, different client grouping, overlapping jobs or a different draft depth can still change the execution path. Explicitly seeded non-greedy requests keep the GPU-only policy described above.

The public three-round coding burst above matched 16 of 16 repeated completions. All three rounds ran 23,301 jobs on the Ryzen. The live cache still adapted, with 55,005, 44,856 and 45,179 expert transfers respectively. The median was 82.4 tokens/s with the final client starting in 643 ms. The live-placement run was 4.6% faster at 86.2 tokens/s, but matched 12 of 16 repeats. A second set of eight prompts matched 16 of 16 at a median 91.0 tokens/s with stable placement. These are repeatability checks within each configuration. One of the public prompts produced a different continuation between the GPU and CPU-assisted configurations.

### Quiet mode under repeated work

Quiet mode now lengthens the rest period in smaller steps as any GPU sensor approaches its existing limit. It also starts backing off when the fan reaches 850 RPM or the CPU reaches 64 °C. These are software pauses. The temperature checks, emergency stops and hardware settings are unchanged.

Two 128-token runs using the same profile matched all 14 individual and eight concurrent output hashes. On the first suite before and after this change, the highest fan samples were 919 and 746 RPM. Short first-token time went from 341 to 301 ms. Eight-client throughput went from 84.0 to 86.3 tokens/s. The 16k first-token measurement went from 10.40 to 10.58 seconds. This is a tradeoff and fan speed varies with the starting temperature. In a further 16 medium-prompt trials the fan reached 1,056 RPM. The combined run peaked at 72 °C on the GPU and 64.4 °C on the CPU.

### Medium prompts on the Ryzen

With four CPU workers and a 35% share, the tiled prefill path now sends cold experts with one or two tokens to AVX2 for batches of 640–2,048 tokens. The existing limit of 64 experts per layer still applies. Adjacent pairs read the same weights. The live cache can promote experts before this step.

Four fresh samples of each size and backend alternated CPU assistance with a GPU control on each build. These are medians for prefill with a one-token output cap, including quiet mode pauses. The control used seeded sampling at temperature 0.001 to keep the CPU path disabled. The hybrid requests used greedy decoding.

| Prompt | GPU control before / after | Singletons only | Including pairs | Median expert transfers before / after |
|---|---:|---:|---:|---:|
| 1,059 tokens of code | 1,357 / 1,359 ms | 1,248 ms | 1,169 ms | 6,552 / 5,973 |
| 2,048 tokens of logs | 1,574 / 1,580 ms | 1,433 ms | 1,382 ms | 5,973 / 5,425 |

The paired policy reduced median prefill by 6.3% on code and 3.6% on logs relative to CPU singletons. A separate 128-token replay matched all 14 individual and eight concurrent output hashes from the previous build. This is a small sample. A change to CPU placement can still alter a generation.

### Sharing the CPU unpack for two inputs

The AVX2 kernel can now unpack a block of 32 MXFP4 weights once and accumulate two independent dot products. The planner puts two-token experts first. At least 16 jobs are required before workers split this prefix by expert. The remaining jobs still split by output feature.

Run `cargo run -p moeon-router --example host --release -- 4` to compare grouping with separate inputs. In a rotating bank of 48 synthetic experts the four-worker median fell from 124.7 to 82.3 µs per token and expert. With six workers it fell from 90.1 to 55.3 µs. Every output bit matched. These measurements include the benefit of grouping the jobs.

The medium-prompt test above already used adjacent jobs before this change. The faster unpack made little difference to the whole request while transfers ran in parallel. At 1,059 tokens the median including pauses went from 1,169 to 1,189 ms, with 998 and 999 ms respectively after subtracting the recorded pauses. At 2,048 tokens it went from 1,382 to 1,425 ms, or 1,056 to 1,064 ms after subtracting pauses. All 14 individual and eight concurrent output hashes matched the previous build. The number of CPU jobs and full expert copies also matched in the medium-prompt test. This improves the isolated kernel without establishing a generation speedup.

### Short retries after a large edit

The cache used to value older 32k checkpoints so highly that inserting the generated tail of a small request could evict its own prompt. A retry then repeated the entire prefill. When choosing a victim, the cache now protects snapshots added or used during the latest admission ahead of older entries. Existing size limits still win if the prompt and answer cannot fit together.

The test ran `python3 tools/context.py --lengths 32768 --marker 809315 --edit` followed by `python3 tools/compare.py --rounds 2 --tokens 128` on a 512 MiB device cache. The test compares target-only decoding with speculation, including sampled text and tools. After the 32k edit, 14 of 24 measured requests restored their prompt in the earlier run and all 24 did after the change. All choices agreed in both runs. With the new policy, the 32k edit still reused 32,512 tokens. The first read and the edit took 30.34 and 1.02 seconds to first visible text. The prior build also achieved 24 hits in an immediate second comparison without the preceding long read. Cache history matters.

A live Pi file read and a two-call Hermes tool request each returned the expected synthetic phrase after this sequence. The server also reserves one stream queue entry for a terminal event. A unit test fills a client's queue, checks that the overflow is explicit and verifies that a second client can continue streaming.

### Reusing sparse attention reads

The indexer scores the visible history to select up to 2,048 positions for sparse attention. In a single conversation a wave now reads two adjacent keys for up to 12 queries. The keys stay on one page because each page has 256 positions. Each dot product keeps its original FP32 order, and all writes respect the individual query's causal boundary. Packed conversations still score independently.

The radix selector fetches independent scores in groups of eight before using them. Short batches over at least 65,536 positions can fetch 32 at once. The last partial group follows the scalar loop. This preserves the lane order used to break ties. Simply asking the compiler to unroll the old loop was much less effective.

Run `cargo run --release --example index` on an idle GPU. Nineteen synthetic cases compared every score and selected index against the original kernels. This included all ties, incomplete pages, nonmultiples of 12 and crossing the 2,048-token dense boundary. These are medians in microseconds on the RX 7900 XTX with a rotating launch order. Clock speed varies with temperature.

| Queries × history | Earlier score | New score | Earlier selection | New selection |
| --- | ---: | ---: | ---: | ---: |
| 256 × 16,384 | 1,268 | 899 | 149 | 109 |
| 256 × 65,536 | 3,917 | 3,134 | 595 | 361 |
| 128 × 131,072 | 3,748 | 2,967 | 1,074 | 369 |
| 1 × 131,072 | 38 | 38 | 401 | 83 |

The score kernel for one query is unchanged. For the all-tie test of three queries over 131,072 keys the selector took 266 µs, down from 424 µs. This is a more difficult case for the shared counters than the synthetic random inputs.

A 128-token replay before and after the index changes matched all 14 individual and eight concurrent output hashes. First token at 4k went from 2.41 to 2.13 seconds and at 16k from 11.34 to 10.02 seconds. The 16k generation rate went from 39.0 to 44.7 tokens/s. The replay on the new build paused for 10.8 seconds instead of 13.6. A short prompt that never reached sparse attention also ran faster. These are individual integration checks and the timings include that variation.

An edit check using 32,768 tokens returned the correct answer after 21.96 seconds, with a second answer in 0.73 seconds after changing the last line. The edit reused 32,512 tokens. The previous observation was 30.34 and 1.02 seconds respectively. Pauses during the two requests fell from 15.30 to 8.41 seconds, explaining most of the difference.

### A long prompt and a one-line edit

The [130,048-token check](results/long-prompt.json) places a six-digit code 5% of the way through a synthetic log. It asks for the code, changes the final line, then asks for the same code in a different format. Both requests must stop on their own and the edited request must reuse a prefix. A single passcode checks the serving path at this length. It is a limited test of retrieval quality.

To reproduce the larger workspace, use the same environment variables as the [quiet MXFP4 baseline](#quiet-mxfp4-baseline), add `MOEON_HOST_CACHE_MIB=4096` and start the server with the following options. Check that the GPU is idle and that you have at least another 4 GiB of host memory available.

```sh
moeon serve nemochonk --port 8080 --context 131072 --batch 16384 --hot 130 --cache-mib 2048
# In another terminal
python3 tools/context.py --lengths 130048 --marker 809315 --percent 5 --edit
```

Both runs retrieved the right code and then returned the revised answer using 129,792 cached tokens and 258 new ones. The first run ended with room for 110 resident experts per layer after making space for the conversation. All values in this table include cooling pauses in the measured request.

| CPU wait setting | First visible text | Fresh tokens/s | First visible text after edit | Cooling across both requests |
| --- | ---: | ---: | ---: | ---: |
| Default | 213.37 s | 609.5 | 0.95 s | 132.55 s |
| `HSA_ENABLE_MWAITX=1` | 240.77 s | 540.2 | 0.93 s | 159.51 s |

The second process used [ROCr's MWAITX setting](https://rocm.docs.amd.com/projects/ROCR-Runtime/en/docs-7.1.0/api-reference/environment_variables.html), which can hint that an AMD CPU should save power while waiting. The CPU reached 67.1 °C in both runs. Subtracting logged pauses from the two complete requests left 82.20 and 82.62 seconds. These are single observations and do not establish that the setting caused the difference. The runtime default stayed unchanged.

### Quiet prefill with HIP events

On the same machine, polling a stream repeatedly kept a ROCm helper thread busy while large GPU jobs ran. Quiet prefill now records one [HIP event](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.0/reference/hip_runtime_api/modules/event_management.html) on the same stream and polls its status with the same backoff. Each stream has its own reusable event. Moeon waits for the event to complete before recording it again. Small expert copies still use the short stream wait.

To compare waits without weights, run the following on an idle GPU. Each row measures 128 launches of the same sparse index kernel with 256 queries and 65,536 keys. The example rotates the test order and includes ROCm helper threads in the process CPU time. Divide ticks by the system clock ticks per second.

```sh
getconf CLK_TCK
MOEON_QUIET=1 cargo run --release --example waits
```

| Wait | Median CPU time | Median wall time |
| --- | ---: | ---: |
| Stream query | 710 ms | 1,063 ms |
| Event query | 50 ms | 1,065 ms |
| Event synchronize | 100 ms | 1,037 ms |

Below are four [fresh server runs](results/long-prompt.json) of the same 130,048-token prompt and edit. The first two are the earlier stream measurements. The event runs use the default ROCr setting. Temperatures and fan speed here are peak server readings during inference. Cooling includes both requests.

| Wait | First text | Fresh tokens/s | Edit | Cooling | CPU | Junction | RPM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stream | 213.37 s | 609.5 | 0.95 s | 132.55 s | 67.1 °C | 70 °C | 1037 |
| stream, MWAITX | 240.76 s | 540.2 | 0.93 s | 159.51 s | 67.1 °C | 68 °C | 1017 |
| event | 113.47 s | 1146.2 | 0.92 s | 40.74 s | 59.0 °C | 73 °C | 918 |
| event, repeat | 129.88 s | 1001.3 | 0.93 s | 53.74 s | 60.8 °C | 74 °C | 746 |

All four runs retrieved the code and reused 129,792 tokens on the edit. The large improvement here comes mostly from shorter cooling pauses. This is a measurement of quiet mode on this host. GPU junction temperature rose a few degrees as the GPU spent more time working. The thresholds, fan policy and power settings stayed the same.

For the event repeat, a build check overlapped server teardown after the two completed requests. The external supervisor terminated the idle process at a CPU reading of 72.1 °C. Both responses and the inference counters above had already been recorded. Subsequent builds wait for the test process to exit and the CPU to cool.

### Sharing GPU allocations across attention pages

On this XTX the driver reports 4 MiB reserved for one 256-token attention page. The logical payload is 2.5 MiB for eight target layers and 2.8125 MiB with the extra draft layer. Allocating small groups of consecutive pages reduces this padding.

| 16,384 new positions | One allocation per page | Grouped | Group size |
| --- | ---: | ---: | ---: |
| Target only | 256 MiB | 160 MiB | 4 |
| With draft | 256 MiB | 184 MiB | 7 |

Run `cargo run --release --example page_alloc` on an idle GPU to measure the difference. With the draft layer, bigger groups can save a few more MiB, but small groups limit how much memory a short checkpoint can keep alive. Only pages needed by this append are allocated. A branch still copies a single partial page. The device prefix budget counts the full requested size of each retained allocation once, including the unused tail of a shared group. The optional RAM archive keeps individual pages.

`cargo run --release --example archive` checks that saving, restoring, branching and extending a shared prefix return exactly the same logits as the original continuations. Test with and without `MOEON_MTP`. The `checkpoints`, `capacity` and `verify` examples cover interior snapshots, changing expert capacity and speculative rollback.

With the same 130,048-token prompt and event wait as above, the [grouped run](results/long-prompt.json) ended with capacity for 115 resident experts in each routed layer, up from 110. That is room for 140 more expert pairs across 28 layers. The first response took 113.22 seconds and the edit took 0.91 seconds, reusing 129,792 tokens. Both answers were correct. The gain is in capacity. Timing was close to the faster of the two previous event runs. Process-wide peaks including shutdown were 75 °C GPU junction, 62.4 °C CPU and 867 RPM. Peak VRAM stayed near the limit because the runtime used the available space for more experts.

### Letting confidence set the draft length

Single-agent completions often alternate between predictable text, such as a tool argument or repeated field, and a less predictable choice. With the optional MTP head, moeon can vary the number of proposed tokens from one to four. It uses the probability of each chosen token within the draft vocabulary. A longer proposal must clear a higher joint probability threshold. The draft's estimate can save a verification row, but has no vote in what the target model emits.

Each HIP workgroup finds the winner of 1,024 logits and computes the sum of their exponentials relative to that winner. A second reduction combines the maxima and rescales their sums. This gives the selected token's probability without downloading the vocabulary or normalizing the entire output on the CPU. The thresholds for a second, third and fourth token are 0.56, 0.86 and 0.93. These values came from a small sweep of coding and structured-output prompts on the development machine. They are heuristics, particularly with a truncated draft vocabulary.

Run `cargo run --release --example confidence` to check the device reduction against a double-precision CPU reference. It covers tied logits, large offsets, partial vocabularies, multiple streams of tokens and the full 262,144-entry vocabulary.

For an end-to-end comparison, use the [quiet MXFP4 setup](#quiet-mxfp4-baseline) with `MOEON_MTP_ADAPTIVE=1`. The client primes one exact prompt per task and disables source lookup. For each task it rotates the order of the draft settings and then reverses it for the next round.

```sh
python3 tools/draft.py --depths 0 2 auto --rounds 2 --tokens 128 --pause 2
```

Depth zero verifies no guesses. Two uses the previous fixed depth. Automatic uses confidence for a single greedy stream. The benchmark checks the whole response and finish reason. Rates exclude the first token, include cooling and sum generated token counts over total decode time.

These [24 measurements](results/adaptive-draft.json) used four synthetic prompts, two rounds and a 128-token cap. The three settings returned the same text and finish reason every time for each task. Rates are generated tokens/s pooled across both rounds.

| Cached prompt | No draft | Two guesses | Adaptive |
| --- | ---: | ---: | ---: |
| Rust slice merge | 41.0 | 63.3 | 72.3 |
| Python file tail | 41.5 | 58.5 | 65.0 |
| Queue review | 42.9 | 48.3 | 49.9 |
| Repeated JSON fields | 44.1 | 103.1 | 126.4 |
| All four | 42.3 | 63.2 | 70.0 |

The fixed path verified 924 guesses and accepted 550. The adaptive path verified 810 and accepted 584. That reduced target passes from 466 to 432. The pooled rate improved by 10.7% relative to two guesses. The review prompt gained much less than repetitive JSON. These prompts also helped select the thresholds, so the result measures this particular workload. Checking answer agreement does not establish that a generated patch passes tests.

On a separate fresh-prompt replay with source lookup enabled, all fourteen single-client response hashes matched the fixed setup, including the tool checks. Seven of the eight simultaneous client responses matched. The adaptive rule only applies to a single greedy stream. Earlier choices can affect later placement of CPU and GPU jobs, and a generated answer may change. The setting is opt-in. See [CPU placement](#keeping-cpu-choices-consistent-on-fresh-prompts) for the numerical limitations.

Two rounds of `python3 tools/compare.py --rounds 2 --tokens 128` on this server matched the target-only choices in all 24 calls, including a seeded sample, a tool call and a stop string. A two-client `python3 tools/workflow.py --marker 719063` replay passed all twelve turns in 5.66 seconds with 82.3% prefix reuse. The server sampled a 71 °C junction peak. An independent monitor covering loading through shutdown recorded a peak fan speed of 965 RPM and a CPU peak of 65.8 °C.

### Starting expert panels during the final transfers

Quiet prefills of 512 to 2,048 rows now record an intermediate HIP event after at least 85% of the missing expert pairs have been copied in stream order. Only matrix panels whose complete weights precede that event are eligible. The GPU can run them while the last transfers finish. All vector tails and remaining panels still wait for the full transfer. This applies when overlap is enabled and at least 64 missing experts and eight early panels qualify.

One process alternated between the original and new schedules. Each run started with an empty conversation. The test held CPU selection stable, kept the live weight cache warm and compared the entire next-token score vector. The [42 passes](results/prefill-staging.json) used source files from revision `23fce2c`, a 4,096-row batch, 144 experts per layer, the local profile, four CPU workers at a 35% target and the Q8_0 draft. Two warmups at each length preceded three rounds in original, new, new, original order. Each score matched bit for bit at its length.

| Fresh tokens | Median original | Median early start | Original excluding cooling | Early start excluding cooling |
| --- | ---: | ---: | ---: | ---: |
| 1,058 | 1,143 ms | 1,080 ms | 916 ms | 865 ms |
| 2,048 | 1,670 ms | 1,602 ms | 1,245 ms | 1,164 ms |
| 4,096 | 3,137 ms | 3,151 ms | 1,652 ms | 1,647 ms |

At 4,096 rows the existing work already covered much of the transfer time. The runtime keeps the original scheduling at that size. The first two columns include cooling and time the forward pass directly. They exclude loading, tokenization and HTTP.

### Broadcast MXFP4 scales from a small table

The AVX2 worker reads a precomputed half-scale for each block of 32
weights. The 1 KiB table is generated by the same scalar decoder at
compile time, including the two subnormal cases and the invalid byte.
Nothing changes in weight storage, activation precision or FMA order.

On the Ryzen 7 5700X, four workers processed 48 synthetic expert pairs
with randomized nibbles per sample. The test rotated the baseline, the lookup,
two unpack variants and three unroll factors over seven timed samples.
Each variant matched the baseline's output bits on the untimed pass.
The table reports the median of three run medians in µs per expert.

| Jobs per submission | Previous | Lookup |
| ---: | ---: | ---: |
| 1 | 146.64 | 136.00 |
| 4 | 140.84 | 128.23 |
| 12 | 143.49 | 132.00 |
| 24 | 146.54 | 132.52 |

Other unroll factors varied by batch size. Moeon kept the simple loop.
These figures isolate CPU service time. GPU work and PCIe transfers
can hide part of it in a real agent turn. Use
`cargo run -p moeon-router --release --example host -- 4` to measure
the shipping kernel with the standard synthetic fixture.

### Keeping RAM available during startup

The loader copies each expert into pinned host memory. The original GGUF
pages can also remain in Linux's file cache, even after the loader has
dropped its own page-table entries. On a 96 GiB system that left very
little completely free memory during a cold load.

After copying a layer, the loader checks `MemFree`. Below 6 GiB it asks
Linux to [reclaim cached ranges](https://man7.org/linux/man-pages/man2/posix_fadvise.2.html)
of the oldest completed expert tensors. This is a best-effort hint on
read-only file handles. No global cache or swap setting changes. If you
restart the engine immediately, Linux may need to read more data from disk.

During an experimental load with an extra 22.31 GiB copy of the down
projections, system swap use reached 6.29 GiB and the run was stopped.
That design was discarded. With one host copy, a guard stopped a second
load when it saw an increase of 210 MiB. The same guard recorded no
growth in swap usage in either of the next two complete server runs with
the file-cache hint. Both retained more than 44 GiB of `MemAvailable`,
which includes memory reclaimable from the file cache.

### Exact zeros in the down projection

A local test packed down weights in 128-row stripes and skipped only
input columns where the activation was exactly zero. In a synthetic
fixture with 16% nonzero inputs, a four-worker AVX2 down projection took
about 25 µs per expert instead of 56 µs. A HIP transfer kernel converted
the same host bytes back to ordinary GPU packets, avoiding a second host
copy. The reconstructed packets matched the input byte for byte.

That microbenchmark did not predict agent performance. The same short replay
ran twice per layout (ordinary and transposed),
including 1K, 4K and 16K inputs and eight concurrent clients. All 14
individual response hashes agreed. Two of eight concurrent hashes differed
between layouts. CPU accumulation order can affect those responses.

| Host layout | Replay wall time¹ | Cooling pauses | Wall time less pauses |
| --- | ---: | ---: | ---: |
| Rows | 39.86 s | 12.20 s | 27.66 s |
| Columns | 35.59 s | 6.05 s | 29.54 s |
| Rows | 36.89 s | 9.78 s | 27.11 s |
| Columns | 42.03 s | 10.89 s | 31.14 s |

¹ Sum of request times with the eight-client burst counted once. All
runs used four workers, a 35% host share, adaptive MTP, 128-token caps
on the performance requests and quiet mode. Cooling varied with the
starting conditions. Subtracting pauses estimates active elapsed time
and still includes transfer and scheduling costs. The overall cost of
changing the layout outweighed the isolated CPU gain. The engine retains
the original row layout.

### Interleaving Q8 vocabulary weights

At load time one HIP workgroup per output row moves 96 original scales
to the start of the row and gathers four 128-element stripes into aligned
16-byte reads. Each row still occupies 3,264 bytes. The target and draft
continue to share a single matrix. Neither the checkpoint nor the order of
the multiply-adds changes. `MOEON_REFERENCE=1` at startup keeps the
original layout.

For 9 through 16 rows, divide the work into two balanced groups. A
10-row verification pass used to run two groups sized for eight rows
each. Now it uses two groups of five.

`cargo run --release --example head` times the original and new
vocabulary kernels in alternating order. All output scores were bitwise
identical to a direct Q8 projection for batch sizes 1 through 16 and
both vocabulary sizes. Here are medians of 11 timings per kernel on
the RX 7900 XTX, in microseconds.

| Vocabulary rows | Inputs | Original | Interleaved |
| ---: | ---: | ---: | ---: |
| 65,536 | 1 | 275 | 267 |
| 65,536 | 8 | 547 | 649 |
| 262,144 | 1 | 1,013 | 984 |
| 262,144 | 3 | 1,188 | 1,063 |
| 262,144 | 5 | 1,525 | 1,389 |
| 262,144 | 8 | 2,096 | 1,980 |
| 262,144 | 10 | 2,844 | 2,219 |
| 262,144 | 16 | 2,905 | 2,771 |

The small eight-input draft projection regressed in this run. The usual
agent configuration uses neural drafts for one or two active sessions
and checks every proposal against all 262,144 target scores. These
timings measure only the final projection. The full-model
`verify` example also matched all vocabulary scores for two sessions
across a page boundary and the sparse attention switch, including the
next steps after correcting a bad draft.

### Overlapping CPU dispatch with the shared path

A temporary variant started the CPU expert workers while the engine submitted GPU attention and the shared feed-forward work. The original implementation already lets the CPU compute while the GPU runs scheduled kernels. The experiment tested both an earlier CPU start and extending CPU prefill work beyond 2,048 tokens.

The 56 fresh passes used the [adaptive quiet setup](#quiet-mxfp4-with-adaptive-drafting), stable CPU placement and input from the workflow, draft and replay sources. Two warmups at each length preceded 12 interleaved measurements. The check compared every value in the final score vector across runs with the same CPU placement and input length. All repeated vectors matched exactly within those groups. The largest GPU junction sample was 71 °C. These are median milliseconds excluding measured cooling pauses.

| Tokens | Current dispatch | Extended CPU range | Early CPU dispatch with extended range |
| ---: | ---: | ---: | ---: |
| 1,058 | 859 | Same as current | 857 |
| 2,048 | 1,154 | Same as current | 1,151 |
| 3,072 | 1,249 | 1,443 | 1,277 |
| 4,096 | 1,623 | 1,817 | 1,650 |

At 4,096 tokens the two experimental paths transferred 7,456 expert pairs compared with 8,294 for the original. Early dispatch hid most of the extra CPU work, but both variants took longer outside cooling pauses. Wall time with cooling fluctuated more, with medians of 3,006, 3,109 and 2,969 ms respectively. The small differences on the two shorter prompts did not justify adding a thread per dispatch. Moeon kept the original implementation.

### Letting the CPU sleep without extra GPU rest periods

Set `MOEON_BLOCKING_SYNC=1` before starting the process to request blocking HIP device waits and blocking event synchronization. The CPU can yield while it waits for GPU work. Quiet mode already requests these flags. Used on its own, the option keeps normal GPU temperature targets and the standard transfer schedule.

On the [standard setup](#standard-mode-on-the-radeon-rx-7900-xtx), the [new run](results/blocking-mxfp4.json) loaded successfully, passed both [real-client checks and all 36 simulated turns](agents.md#two-clients-using-normal-gpu-pacing), finished the full three-round comparison and shut down cleanly. The CPU started at 54.75 °C. Its hottest recorded sample during the first 46 seconds was 61.9 °C. The two previous starts began at 59 and 56.5 °C and peaked at 70.4 and 71.8 °C in the same interval. These observations have different starting conditions. They do not establish a specific temperature reduction. Over the complete new process the CPU reached 71.875 °C, the GPU hotspot reached 82 °C and the fan peaked at 1,165 RPM. Swap use stayed flat.

| Measurement | Standard waits | Blocking waits |
| --- | ---: | ---: |
| 1,058 tokens of code to first token | 879 ms | 829 ms |
| 4,096 tokens to first token | 1.83 s | 1.86 s |
| 16,360 tokens to first token | 7.96 s | 8.15 s |
| Short generation, tok/s | 87.79 | 87.12 |
| Generation after 4,096 tokens, tok/s | 82.28 | 80.33 |
| Generation after 16,360 tokens, tok/s | 78.20 | 78.07 |
| Eight clients combined, tok/s | 143.17 | 141.33 |

Both suites passed all 12 sanity tests. The blocking run started after 40 client and workflow requests, so its expert residency differed even though all timed inputs were uncached. Of 26 individual responses including warmups, 25 agreed on visible text and tool arguments. The first short explanation changed. In concurrent generation 20 of 24 text hashes matched. The results show similar speed with different CPU waiting behavior. Standard waits remain the default.

### Following expert weights through a 4K prompt

Why does a larger expert cache yield a small change in generation speed? Traces from three fresh processes cover the first 4,096-token record summary. All three produced the same 404 tokens including reasoning, with 188 target passes after the prompt and 215 accepted speculative tokens. [Full measurements](results/expert-transfers.json) also include a one-token code check, a short explanation and a 16,360-token input. The short response changed between the two cache sizes. Both longer responses matched.

The test used the [standard setup](#standard-mode-on-the-radeon-rx-7900-xtx) with blocking HIP waits and added CPU and GPU timing probes. A 1,058-token code warmup and a single timed code check preceded the chat warmup and the three single-stream requests. Four seconds separated requests. The profiler adds overhead. The 4K request in the first column took 6.38 seconds versus 6.07 seconds in the first standard round. The standard round also used two more code samples and different CPU wait flags. These one-round diagnostics show where time went. Use the uninstrumented benchmark for headline throughput.

| 4,096-token input | 144 slots per layer, 4 workers at 35% | 165 slots, 4 workers at 35% | 165 slots, 6 workers at 45% |
| --- | ---: | ---: | ---: |
| Prefill weight transfers | 24.51 GB | 23.27 GB | 23.27 GB |
| Decode weight transfers | 54.44 GB | 47.86 GB | 42.53 GB |
| Decode routes already in VRAM | 82.11% | 84.66% | 84.66% |
| GPU interval waiting for CPU experts | 662 ms | 517 ms | 643 ms |
| Further GPU wait for transferred weights | 423 ms | 379 ms | 183 ms |
| First token | 1.71 s | 1.74 s | 1.71 s |
| Generation | 85.6 tok/s | 88.2 tok/s | 88.6 tok/s |

Each transferred expert includes both matrices, 3,342,336 bytes in total. The transfer figures count logical bytes submitted to HIP in decimal gigabytes. The larger cache started at 4,620 expert slots. During the 4K request, context allocations reduced it to 4,480. The 165-slot run left little VRAM headroom, with observed device usage reaching 24,487 MiB. Start with the smaller cache for concurrent or long sessions.

The first run spent 4.71 seconds generating after the first token. The two GPU wait intervals above account for about 1.09 seconds. The host clock also recorded 1.83 seconds waiting for routing results and 1.53 seconds in CPU expert work. **The clocks overlap.** The host can wait while the GPU computes, or compute while copies run. Adding the host times to the GPU waits would double count work. Actual route planning on the host took only 20 ms across the entire decode.

Moving more work to the CPU reduced transfers again, but more CPU work became visible on the GPU timeline. Going from the second to the third setting saved almost 196 ms of transfer wait and added 126 ms to the CPU expert interval. Generation changed by less than one token/s. A larger cache or more CPU workers alone did little to close the gap to [the previous engine](#comparing-the-previous-engine).

Across these runs the fraction of all routes that hit VRAM ranged from 81.85% to 85.97% during generation and 46.63% to 64.53% during prefill. The cache counter measures route hits. It differs from prefix reuse, which was zero on the measured prompts. All three processes exited normally, with no observed growth in swap use. A previous attempt to start profiling immediately after loading reached the development CPU guard during warmup. Each successful run started after the CPU cooled to 54 °C or lower.

### Timing each pass on the host and GPU

To reproduce the breakdown on your own prompts, start a separate local server with tracing enabled. Set the same model, draft head, CPU worker count and cache settings you use for benchmarking. Redirect standard error to a local file.

```sh
MOEON_TRACE=1 moeon serve nemochonk --port 8181 2> "$HOME/moeon-trace.log"
```

Send your requests to that port, wait for the responses to finish and run these commands from the repository root.

```sh
python3 tools/timings.py "$HOME/moeon-trace.log"
python3 tools/timings.py "$HOME/moeon-trace.log" --max-rows 16
python3 tools/timings.py "$HOME/moeon-trace.log" --min-rows 17
```

Each `host target` line reports wall time and expert traffic for one pass. Each `trace target` line gives intervals between events on the compute stream. The tool pairs them, sums the microsecond counters and reports milliseconds. The row filters select the total number of input rows in a pass across all sequences. A three-row verification counts once. A one-token extension of a cached prompt can also be small. The filters alone cannot distinguish the two. The `verification_passes` count is explicit. Draft events always cover the entire log and appear under `full_log`.

- `route_wait` measures how long the host waited for the routing fence. Work already queued on the GPU can account for most of this interval.
- `input_wait` measures the remaining wait for a selective activation copy after submitting weight transfers.
- `plan` builds the placement plan. `submit` includes writing descriptors and submitting copies. The GPU and DMA engines can still be busy after submission.
- `cpu_experts` covers inline CPU work and submission of its results. In [overlapped prefill](#keeping-the-gpu-busy-during-cpu-prefill), `prefill_join` measures only the remaining wait for the CPU after submitting the GPU work. `output_wait` ends at the final device synchronization before the host reads predictions.
- `elapsed_target_ms` includes target preparation, execution, cooling and output reads. It excludes draft passes and HTTP work. Adding the CPU and GPU intervals would count overlapping work twice.

Tracing adds event overhead and suspends layer interleaving. Unset `MOEON_TRACE` for throughput comparisons. Run `python3 -B tools/test_timings.py` to check the report without a GPU.

### Dispatching experts on the compute stream

A route table holds a few small records per token, while one cold expert pair needs 3.19 MiB of weights. The compute stream can read the table from mapped host memory in a single kernel. That removes a transfer event from the path to resident work. Weight copies stay on their own stream. The event that protects the cold weights is still required. Quiet mode already used the compute stream for descriptors.

Two controlled studies used the [same test settings](results/expert-dispatch.json) and real weights. Each study tokenized a code review request for each of eight files, consumed a 192-token prefix, then replayed 80 fixed positions. One session used three input rows per verification. Eight sessions used one row each per pass. Every path ran at every position over four rotations after one warmup cycle. The table shows mean wall time per pass including any in-pass thermal waits.

| Descriptor and transfer path | One session | Eight sessions |
| --- | ---: | ---: |
| DMA descriptors, GPU waits for weights | 22.91 ms | 54.39 ms |
| Compute descriptors, GPU waits for weights | 22.27 ms | **53.69 ms** |
| Compute descriptors, CPU waits for weights | **22.22 ms** | 54.42 ms |
| Expert kernels read mapped descriptors directly | 23.29 ms | 56.25 ms |

Compute descriptors with a GPU wait beat the DMA baseline at 64 of 80 solo positions and 66 of 80 concurrent positions. In a separate experiment the GPU launched resident work before host planning. In isolation this reduced the solo mean from 23.03 to 22.88 ms, and the eight-session mean from 54.39 to 54.22 ms. Pairing repeated expert IDs on the GPU gave 22.90 and 54.69 ms. The extra routing kernels showed little benefit and were removed.

Every rotation matched all 66 greedy output fields per row bit for bit, including the winning text ID and score. This check covers the compact scores returned to greedy decoding. The first attempt hit a local 72 °C CPU cutoff. The repeat runs included untimed cooling breaks between steps. Both complete experiments stayed at or below 69.13 °C CPU and 79 °C GPU junction.

After switching to compute descriptors, a [three-round HTTP replay](results/compute-descriptors.json) using blocking waits passed all 12 sanity tasks. All 26 sequential and 24 concurrent text and reasoning hashes matched the [standard run](#standard-mode-on-the-radeon-rx-7900-xtx). The medians were 90.24 tokens/s short, 83.04 at 4K and 79.70 at 16K. Eight clients shared 143.05 tokens/s. This run reached 84 °C at the GPU junction and 70.5 °C on the CPU, with no observed swap growth. Small differences between runs can include cooling effects and the change to blocking waits.

### Gathering expert inputs once

When many tokens choose the same expert, scattering their input reads over different rows wastes work. A HIP kernel now gathers the 768 activations per route once. It stores the same half-precision values the matrix instruction would have received, in feature-major fragments of 16. A wave computes up to 64 tokens by 32 features in each projection. The gather reuses the 4,096-float scratch row after the shared feed-forward layer. Ten routed rows need 15,360 bytes, leaving 1,024 bytes unused. The step adds no persistent VRAM allocation.

Run `cargo run --release --example wide` with `MOEON_MODEL` set. The test uses 144 experts from block 3, a nonzero starting descriptor, repeated token indices and reversed output ranks. It rotates the first kernel on each of 12 rounds. The table shows median microseconds for both projections, including the gather. All outputs were bitwise identical on all ten shapes.

| Tokens per expert | Direct, narrow | Previous wide kernel | Gathered |
| ---: | ---: | ---: | ---: |
| 6 | **1,084** | 1,502 | 1,213 |
| 12 | **1,154** | 1,397 | 1,183 |
| 24 | 1,482 | 1,610 | **1,356** |
| 64 | 2,954 | 2,268 | **2,109** |
| 128 | 5,338 | 4,014 | **3,581** |
| Mixed (15,480 routes) | 4,810 | 4,302 | **3,922** |

Small groups still use direct reads if the average is at most 16 and every group fits in 32 rows. The new gather, up and down kernels reported zero scratch bytes on gfx1100 with Clang 21. Their vector register counts were 27, 145 and 146 respectively.

The first HTTP run completed the 26 sequential requests, all 12 sanity checks within them, and two of three eight-client rounds. The measured median time to the first token changed from 1.823 to 1.795 seconds at 4K and from 8.016 to 7.948 seconds at 16K. All 42 completed response hashes matched the compute-descriptor run. A 72 °C CPU cutoff stopped the last burst, so those timings are exploratory.

### CPU pacing with the standard GPU settings

Set `MOEON_CPU_PACING=1` to require the Linux AMD k10temp sensor alongside the GPU sensors. Both launchers enable this option. The [AM4 launcher](#am4-profile) sets `MOEON_CPU_TARGET_C=85` by default. Standard mode accepts targets from 60 to 85 °C. The engine pauses at the configured target and sets the resume threshold 1 °C lower. With a target of 85 °C it stays paused at 84 °C and resumes below 84 °C once the GPU has also cooled.

Without an explicit target, the AVX2 launcher and direct invocations with CPU pacing keep the original 69.5 °C pause and 69 °C resume thresholds. [Quiet mode](#quiet-operation) keeps its own 67 °C and 66 °C thresholds. When a CPU sensor is active, a reading of 90 °C or higher stops inference independently of the pacing target. The `cpu_pacing` field in `/stats` and the benchmark report shows `target_c`, `resume_below_c` and `stop_c`. It is null without a CPU sensor.

The engine reads [k10temp Tctl](https://docs.kernel.org/hwmon/k10temp.html) and leaves system power and fan settings unchanged. The engine stop coincides with the [Ryzen 7 5700X maximum operating temperature](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-5000-series/amd-ryzen-7-5700x.html). Temperatures can rise between samples, and model loading and shutdown occur outside generation pacing. Verify cooling and the processor’s operating limit when choosing a target.

The external supervisor on the AM4 test host stops standard benchmarks at 88 °C CPU or 89 °C on any GPU sensor, including during loading and shutdown. It runs separately from `moeon bench`. Historical results retain the thresholds used for each run.

The first pacing experiment used a 68 °C CPU threshold and a full synchronization on large batches. The [next experiment](results/cpu-pacing.json) used 69.5 °C with brief sleeps between HIP event queries. Each completed all three rounds and returned the same 50 response hashes as [compute descriptors](#dispatching-experts-on-the-compute-stream), including all 12 sanity responses.

| Pacing experiment | Total cooling | 1,058-token first token | 4K generation | 16K first token | Eight clients together |
| --- | ---: | ---: | ---: | ---: | ---: |
| 68 °C and synchronization | 69.18 s | 2.167 s | 80.74 tok/s | 11.21 s | 91.39 tok/s |
| 69.5 °C and event polling | 28.64 s | 0.879 s | 80.99 tok/s | 8.21 s | 126.67 tok/s |

Cooling totals include all prompts and warmups. The other columns are medians. CPU pacing is opt-in. The earlier unpaced run could complete eight simultaneous streams faster, at 143.05 tokens/s combined. The later experiment also changed the expert kernels, so the two paced runs are the more direct comparison. The CPU and GPU readings describe this one system. The second run peaked at 69.5 °C on the CPU and 82 °C at the GPU junction. Neither run showed growth in swap use.

### Rewriting a file through a tool

An agent often reads a file and returns most of it unchanged in a `write_file` argument. In a JSON string the quotes and newlines have a second spelling. Indexing the original text alone breaks long matches at those positions. When tools and lookup are enabled, moeon also indexes escaped multiline tool output, including a version with line numbers removed when available. It keeps at most 32 source variants per request and budgets up to 1 MiB for the extra escaped strings. This leaves the actual prompt and its prefix key untouched.

For a single greedy stream generating arguments with source variants and a neural draft available, a match of 8 to 13 tokens can supply up to four proposals. At 14 or more it can supply seven. Shorter matches fall back to the draft head. The target model and normal decoder still verify each token. Ordinary messages retain the six-token lookup limit.

Run this on an idle server with the [standard settings](#standard-mode-on-the-radeon-rx-7900-xtx), blocking HIP waits and CPU pacing. Use the same model and draft for both modes. The test warms each prompt with one token, then alternates the order of the two modes across rounds.

```sh
python3 tools/edits.py --rounds 2 --tokens 384 --pause 3
```

The [test fixture](../tools/edits.py) asks for one change from `PUT` to `PATCH` in a Python file. It supplies the file as plain text, numbered lines, or numbered lines wrapped in JSON. It checks the complete decoded argument including trailing whitespace, the function name and the finish reason. No generated code runs. Each mode generated 1,218 tokens after the first token of each response. These are pooled decode rates on cached prompts. They exclude prefill, tool execution and time to the first token.

| Experiment | Lookup rule | Target passes | Accepted copies | Decode time | Tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Instrumented | Previous | 318 | 362 / 768 | 7.98 s | 152.6 |
| Instrumented | Add escaped text | 216 | 924 / 1,062 | 5.53 s | 220.1 |
| Instrumented | Escaped text and length rule | 204 | 842 / 862 | 5.12 s | 237.9 |
| Release build | Lookup off, neural draft on | 328 | 0 / 0 | 7.27 s | 167.6 |
| Release build | Lookup and neural draft on | 204 | 842 / 874 | 5.11 s | 238.4 |

All 30 requests proposed exactly the expected file. The instrumented server accepted a separate rule for each request and recorded expert counters. The release build restricts the length rule to tool arguments and keeps its normal proposal limits elsewhere. Compare rows within the same experiment. The release build used 38% fewer verification passes with lookup and took 30% less decode time. Neither release row needed thermal pauses during timed decoding.

The improvement depends on copying long spans. In [the same data](results/agent-edits.json), a separate test used five held-out text prompts, two rounds and three lookup rules. All three produced matching choices on every prompt. Their pooled rates were 149.0, 148.9 and 149.4 tokens/s. This is why the new length rule applies to arguments only. Use the [fresh 4K and 16K results](#standard-mode-on-the-radeon-rx-7900-xtx) for general chat performance.

The same server passed all six checks in `tools/compare.py --rounds 1` with identical choices after ignoring generated call IDs. Two rounds of `tools/workflow.py --clients 2 --rows 36 --rounds 2` completed all four simulated workflows correctly. The GPU hotspot reached 82 °C, the CPU reached 69 °C and swap use stayed flat.

### How much work to leave on the CPU

A six-worker experiment varied which expert misses go to the CPU. The normal layout keeps both MXFP4 matrices in row order. The experimental layout transposes the down projection within the existing host allocation. It skips exact zeros on the CPU and converts back to the original layout during transfers to the GPU. This uses one host copy. Both tests completed with zero growth in swap use.

Each column reports mean milliseconds for one model pass, so lower is better. Each layout ran a warmup and four cycles of 56 positions, rotating the policy at each position. The one-stream case verifies three rows together. The eight-stream case advances eight independent streams by one token. The live cache carries over between policies. A policy that avoids promotions for a single pass can still benefit from promotions made on previous passes.

| CPU budget | One stream, normal | One stream, transposed | Eight streams, normal | Eight streams, transposed |
| --- | ---: | ---: | ---: | ---: |
| 35% | 20.28 | 22.46 | 51.66 | 55.27 |
| 60% | 20.45 | 20.62 | 54.65 | 45.98 |
| All eligible singletons | 20.89 | 20.73 | 59.86 | 46.26 |
| All misses, skip promotions | 22.23 | 19.18 | 61.90 | 48.12 |

Reducing transfers alone made the original layout slower. The transposed layout benefited when the CPU received a larger share. Changing the CPU assignments also changed rounding. Relative to each layout's own warmup with a 35% budget, the selected token changed at 5 of 2,464 positions with normal storage and 10 of 2,464 with the transposed layout. These are fixed-input tests. They do not measure free-running completion quality. The experiment leaves the default host layout and CPU budget unchanged.

### Preparing the router and experts together

To repeat the streaming test, use the [standard setup](#standard-mode-on-the-radeon-rx-7900-xtx) with `MOEON_CPU_PACING=1` and `MOEON_BLOCKING_SYNC=1` in the server environment. See the [complete measurements](results/short-routing.json) for the options and all three rounds.

Before a routed layer starts attention, it projects the same 3,072 input features into 512 gate scores and 768 latent features for the experts. At one to eight rows, moeon launches these two operations together. The first 64 or 128 workgroups read the original F32 gates. The remaining 96 compute the Q8 projection. With CPU workers enabled, a second launch selects the ten routes and publishes the latent rows for the workers. The neural draft also uses the joint projection.

Run `cargo run --release --example short_routing` with `MOEON_MODEL` set. It checks all gate scores, latent features, expert IDs and normalized weights against the earlier kernels on 12 routed blocks at each batch size. All 96 input shapes and weight sets matched bit for bit. These are isolated medians in microseconds per block. Each of the 21 timings covers 12 different weight sets. The first method rotates between iterations.

| Rows | Four separate operations | Combined selection and output | Both pairs combined |
| ---: | ---: | ---: | ---: |
| 1 | 82.95 | 78.08 | 32.37 |
| 2 | 84.26 | 79.43 | 32.37 |
| 3 | 87.52 | 85.36 | 33.80 |
| 4 | 82.24 | 79.61 | 30.70 |
| 5 | 82.76 | 81.40 | 31.55 |
| 6 | 87.44 | 84.89 | 33.93 |
| 7 | 90.12 | 87.89 | 33.27 |
| 8 | 76.68 | 74.82 | 34.30 |

A separate experiment used four AVX2 workers at 35% with stable CPU placement. It replayed a fixed continuation for one stream verifying three tokens at a time and eight streams generating one token each. At each position it rotated between the earlier router, the new router and a change to when CPU jobs start, alone and together. The table shows mean target time over 72 positions per method after warmup. The input positions were fixed so all four variants saw the same tokens.

| Pass | Earlier router | Combined router | Later CPU dispatch | Both |
| --- | ---: | ---: | ---: | ---: |
| One stream, three rows | 22.26 ms | 21.24 ms | 22.09 ms | 21.12 ms |
| Eight streams, one row each | 54.61 ms | 53.38 ms | 54.45 ms | 53.70 ms |

All 66 compact output fields matched the warmup at all 3,168 checked positions. Launching the remaining GPU expert jobs before starting CPU computation had inconsistent effects. The normal scheduling order stays in place. The combined projection cut the time per pass by 4.6% for one stream and 2.3% for eight. The GPU hotspot peaked at 77 °C during this test.

A repeat of the [three-round streaming test](results/short-routing.json) used adaptive drafting, four AVX2 workers at 35%, blocking HIP waits and [CPU pacing](results/cpu-pacing.json). The 4K prompt produced 404, 473 and 452 tokens. After the first token the measured rates were 99.7, 87.0 and 85.2 tokens/s. All 12 sanity checks passed.

| Median over three rounds | Previous build with CPU pacing | Joint projection with CPU pacing |
| --- | ---: | ---: |
| 1,058 fresh code tokens, first token | 879 ms | 879 ms |
| Short generation | 82.0 tok/s | 94.0 tok/s |
| 4,096 fresh tokens, first token | 1.83 s | 1.78 s |
| 4,096 fresh tokens, generation | 81.0 tok/s | 87.0 tok/s |
| 16,360 fresh tokens, first token | 8.21 s | 7.75 s |
| 16,360 fresh tokens, generation | 75.9 tok/s | 82.3 tok/s |
| Eight concurrent streams, combined | 126.7 tok/s | 142.6 tok/s |

Cooling pauses differed between launches. Subtracting each request's recorded pauses from its elapsed time before taking the median gives 6.15 to 5.90 seconds for 4K and 11.21 to 10.86 seconds for 16K. This is a diagnostic. The table includes all pauses. In the new run the GPU hotspot peaked at 82 °C, the fan at 1,209 RPM and swap use stayed flat. Peak CPU temperature was 69.25 °C. All 26 sequential response digests and 24 digests from the eight-stream runs matched the earlier CPU-paced run.

### Comparing one identical 4K response

The [earlier 0.6.21 benchmark](https://github.com/tuukka-miettinen/Pyroclast/tree/linux-avx2/docs/bench-results/mainframe-ddr4-3200-20261226/upstream-0621) and the [joint projection run](results/short-routing.json) used the same computer, model checkpoint and 4,096-token request. In round one, the concatenated answer and reasoning had the same digest in both engines. Three of the nine single-stream performance responses matched this way. The other six can differ in content even when the lengths agree.

| First 4K request | Pyroclast 0.6.21 | moeon 2d05fcf |
| --- | ---: | ---: |
| Generated tokens | 404 | 404 |
| Time after first token | 2.562 s | 4.041 s |
| Generation | 157.3 tok/s | 99.7 tok/s |
| Tokens per model pass | 2.07 | 2.14 |
| Approximate time per pass | 13.2 ms | 21.5 ms |
| Expert slots at startup | 4,830 | 4,032 |

The older server reported its tokens per pass rounded to two decimals. Dividing by its decode rate gives the approximate pass time. Moeon generated 403 tokens after the first across 188 verification passes. The second launch of the earlier engine reported 157.5 tokens/s and 2.07 tokens per pass for this case. Slots at startup can differ from actual residency under context pressure.

For this response the draft already earned a similar number of tokens per pass. The main difference is the cost of each pass. The [earlier moeon profile](#following-expert-weights-through-a-4k-prompt) identified visible waits for CPU computation and expert transfers. Other costs include GPU projections, attention, the recurrent state update and the draft itself. The profile does not establish how much each cost accounts for in the gap between engines.

### Testing a higher pacing temperature

A [repeat of the joint projection run](results/pacing-trial.json) isolated pacing by temporarily changing the software thresholds. The test raised the small-batch GPU hotspot trigger from 79 °C to 81 °C and the large-batch trigger from 76 °C to 78 °C. Power, fan controls and the independent 89 °C GPU stop were unchanged. The CPU pacing threshold stayed at 69.5 °C.

All 50 response digests matched and the 12 sanity tests passed. Median generation changed from 87.0 to 87.9 tokens/s after 4K and 82.3 to 85.8 after 16K. Short generation fell from 94.0 to 87.5 and combined throughput with eight requests fell from 142.6 to 136.4. The GPU hotspot peaked at 84 °C and the CPU at 69.5 °C. Swap use stayed flat. Moeon kept the original thresholds because the higher setting did not consistently improve these workloads.

### Why the generation gap is larger than one kernel

Here is a deliberately optimistic test on the RX 7900 XTX and Ryzen 7 5700X. With the same MXFP4 model, a batch capacity of 4,096 and 144 slots per routed layer, the benchmark saved a prefix, repeated a fixed continuation until every selected expert was resident, and timed the next passes. Each timing is the median of 20 interleaved target passes. A second implementation used a GPU lookup table for the frozen expert addresses. A third added a CPU wait for each routing result to that table. All three returned identical token IDs and compact scores in these checks.

| Prefix | Rows per pass | Regular dispatch | GPU table | GPU table and CPU wait |
| --- | ---: | ---: | ---: | ---: |
| 384 | 3 | 13.27 ms | 12.93 ms | 13.16 ms |
| 4,096 | 1 | 10.92 ms | 10.48 ms | 10.75 ms |
| 4,096 | 2 | 12.78 ms | 12.29 ms | 12.62 ms |
| 4,096 | 3 | 13.96 ms | 13.66 ms | 13.92 ms |
| 4,096 | 5 | 16.77 ms | 16.94 ms | 17.13 ms |
| 4,096 | 8 | 21.31 ms | 22.02 ms | 22.22 ms |

These times exclude drafting, snapshot creation and restoring the prefix. They cannot be converted into a serving rate by counting every input row as an accepted token. The earlier engine averaged about 13.2 ms across a **mixture** of pass sizes on the [matched 4K answer](#comparing-one-identical-4k-response), including its own draft work. Both engines use Rust and HIP. Avoiding cold transfers alone leaves substantial work in the projections, recurrent updates and expert kernels.

A separate run tested predicting routes for the next layer using two extra gate evaluations. The test counted each unique expert once per layer and pass across short batches of up to 16 rows. Of 147,926 actual misses, the prediction before attention found 68.7% and the prediction just after attention found 75.9%. Of the experts predicted missing, 59.6% and 76.3% respectively were needed. Requiring agreement raised precision to 84.5% but covered 62.5% of the misses. Sending every prediction over PCIe would spend bandwidth on unused weights.

Uneven layer capacities also gave a small change. A placement fitted on 1,160 passes from a separate coding trace shifted the 4,032 slots to 3,992 permanent slots plus 40 more staging slots. On a held-out trace with 23,128 routed layer steps, the equal-size simulation exactly reproduced all recorded placement counts. The uneven layout then predicted 0.8% fewer expert copies for short batches. One live run returned the same 404-token answer at 95.0 tokens/s after 4K, versus 99.7 in the first round with equal banks. Excluding recorded thermal pauses, the whole request took 5.09 versus 5.26 seconds. All 12 sanity tests passed. Sequential digests agreed on all 18 overlapping cases and concurrent digests on 6 of 8. The comparison used one round versus the first repetition of a three-round run, with different cache histories. Equal capacities remain the default.

### Starting prefill work during the last transfers

With a 512 to 4,096 token batch, start processing the first group of newly transferred experts once the transfer stream has sent at least 85% of the scheduled weights. The compute stream waits only for the corresponding GPU event. A second event still protects the remaining work. Quiet mode keeps its earlier host wait and 2,048-token ceiling. The [HybriMoE scheduling study](https://arxiv.org/html/2504.05897v1) also motivated testing an alternative that moves experts with more token assignments first.

The timings cover a fresh forward pass through the final vocabulary scores, without the HTTP server. The coding prompt used the same prefix at each size. Each column gives the median of three interleaved runs after two warmups per size, including thermal pauses. The RX 7900 XTX used 144 resident slots per layer, a batch capacity of 4,096, and a preloaded expert histogram. The Ryzen 7 5700X used DDR4-3200, four workers, a 35% budget, stable placement, blocking waits and CPU pacing.

| Tokens | Wait for all | 85% in transfer order | 85% sorted | 60% sorted |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 727 ms | **704 ms** | 717 ms | 715 ms |
| 1,058 | 854 ms | **807 ms** | 815 ms | 819 ms |
| 2,048 | 1,120 ms | **1,056 ms** | 1,071 ms | 1,080 ms |
| 4,096 | 1,805 ms | 1,790 ms | 1,788 ms | **1,772 ms** |

At each input size all 14 passes returned bitwise-identical final-position scores. The ordinary 85% split saved 5.6% at 1,058 tokens and 5.7% at 2,048. At 4,096 the 0.8% change was smaller than run-to-run variation. Moeon kept the original transfer order. The GPU hotspot peaked at 80 °C and the CPU at 64.9 °C with no swap growth. [All 56 measurements](results/prefill-overlap.json) include both elapsed time and time after subtracting cooling pauses.

### Sharing sparse expert weights between the CPU and GPU

Set `MOEON_SPARSE_EXPERTS=1` before loading the model to try this path. It requires AVX2, FMA and F16C on the host. A GPU-only dispatch can use the layout too. The default remains row storage, and `MOEON_REFERENCE` at startup takes precedence. The GGUF stays unchanged.

In the routed feed-forward block the first matrix expands a token to 4,096 features, and the second projects them back to 768. A squared ReLU produces many exact zeros. For a zero input, the corresponding column of the second matrix contributes nothing. Storing each column contiguously lets the kernel skip that read. This follows the same broad approach as [Pyroclast](https://github.com/AlienTekOrigin/Pyroclast), with independently implemented Rust and HIP kernels.

* The loader rearranges the second matrix into 128-output stripes. Each 32-feature block has 128 exponents followed by 32 cache lines of packed MXFP4. One host copy serves both AVX2 workers and PCIe transfers. There is no extra copy of all the down projections.
* On the CPU, each activation mask identifies the columns to read. A worker prefetches the next live columns while it accumulates the current block. For batches through eight rows, CPU workers can take a repeated expert with two inputs as well as a single input. Stable CPU placement keeps its original assignment rule.
* On the GPU, a wave of 32 lanes identifies nonzero inputs, reads their columns and accumulates in FP32. Short dispatches split the projection into eight parts and finish in the original route order. The extra workspace reuses the shared feed-forward input buffer.
* For matrix batches, threads transpose columns in shared memory as they load the next weight tile. The matrix units then see the same values in the same order. Host and GPU expert work can overlap even when the CPU handles every miss.

The input, scales and nibbles are preserved. Changing a floating-point summation order can change a close token choice and subsequent text. An earlier prototype converted weights back to rows during PCIe transfers. Its 4K first token took 2.02 seconds and it handled eight streams at 158 tokens/s combined. Keeping the same format on both sides removed that conversion.

To check the packed data and kernels locally with `MOEON_MODEL` set, run

```sh
cargo test --locked -p moeon-router
cargo run --release --locked -p moeon-core --example columns
MOEON_SPARSE_EXPERTS=1 MOEON_CPU_WORKERS=0 cargo run --release --locked --example verify
```

The GPU check used real weights at 0%, 1%, 16%, 50% and 100% input density. The largest relative L2 error for an individual output row was 1.36 × 10⁻⁷ compared with the regular FP32 vector kernel. Twelve matrix panels spanning 327 rows matched bit for bit. On the full model with CPU execution disabled, both speculative lanes matched direct execution at all five tested acceptance boundaries, including the corrected continuations. These tests compare numeric kernels and the verification algorithm. They do not guarantee that changing expert placement preserves generated text.

### Streaming with sparse projections

The [three streaming rounds](results/sparse-mxfp4.json) on [e064294](https://github.com/tuukka-miettinen/moeon/commit/e064294) used the same target, Q8_0 draft, local expert profile and prompts as the [previous run](results/short-routing.json). This configuration also increases the CPU worker count from four to eight, the CPU share from 35% to 62% of misses where eligible, and the maximum VRAM allocation from 144 to 159 experts per routed layer. It includes the [new prefill transfer schedule](results/prefill-overlap.json). The comparison measures all of these changes together.

To repeat this on a free 24 GiB GPU, follow the [standard setup](#standard-mode-on-the-radeon-rx-7900-xtx) for the model, draft, profile and build. Allow extra startup time for the weight conversion. This machine had 1.47 GiB of VRAM left immediately after startup. For concurrent long contexts, the runtime can release expert slots for conversation state. Reduce `--hot` if the initial allocation fails.

```sh
unset MOEON_QUIET MOEON_REFERENCE MOEON_CPU_STABLE
MOEON_SPARSE_EXPERTS=1 MOEON_CPU_WORKERS=8 MOEON_CPU_SHARE=62 \
  MOEON_MTP_VOCAB=65536 MOEON_MTP_ADAPTIVE=1 \
  MOEON_BLOCKING_SYNC=1 MOEON_CPU_PACING=1 \
  target/release/moeon serve nemochonk --port 8080 --batch 4096 --hot 159 --cache-mib 512
```

| Median over three rounds | Previous build | Sparse configuration |
| --- | ---: | ---: |
| 1,058 fresh code tokens, first token | 879 ms | 802 ms |
| Short generation | 94.0 tok/s | 107.8 tok/s |
| 4,096 fresh tokens, first token | 1.78 s | 1.65 s |
| 4,096 fresh tokens, generation | 87.0 tok/s | 99.5 tok/s |
| 16,360 fresh tokens, first token | 7.75 s | 7.35 s |
| 16,360 fresh tokens, generation | 82.3 tok/s | 91.9 tok/s |
| Eight clients, combined including prefill | 142.6 tok/s | 181.9 tok/s |

The three 4K completions had 441, 432 and 353 tokens at 112.9, 99.0 and 99.5 tokens/s. All 12 sanity checks passed. Answer and reasoning digests matched the previous run on 20 of 26 sequential requests including warmups and checks, and 17 of 24 concurrent requests. All six 4K and 16K digests changed. These are elapsed-time measurements with real generation. The [older identical-response comparison](#comparing-one-identical-4k-response) applies to that earlier build only.

The GPU hotspot reached 82 °C, the CPU reached 65.625 °C and the highest observed device allocation was 24,387 MiB. Swap use did not increase. The rates include thermal pauses.

### Timing the same 404-token continuation

To separate text variation from compute time, a local diagnostic took the 4,096-token synthetic record prompt and the 404-token continuation from the [identical-response case](#comparing-one-identical-4k-response). The sparse configuration generated candidates from each prefix. The test recorded the candidates and how far the continuation followed them. Then both configurations ran those same 193 groups of two to five inputs, including rejected candidates. At every step the target evaluated the whole group. Only the matching prefix entered the next step. The draft ran on both sides, even if its own predictions differed from the recorded candidates.

The diagnostic saved the prompt state, expert scores and slot assignments, restoring the corresponding weights for each repeat. Each configuration ran one warmup and two timed repeats. The table gives means per group across the 386 timed passes per configuration. It excludes thermal pauses, restoring the starting state, model loading and prompt processing.

| Configuration on e064294 | Target verification | Draft | Both | Expert pairs transferred | CPU rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rows, 144 slots per layer, four workers at 35% | 19.080 ms | 1.547 ms | 20.627 ms | 85.4 | 37.6 |
| Sparse, 159 slots per layer, eight workers at 62% | 17.541 ms | 1.537 ms | 19.078 ms | 60.4 | 48.7 |

This reduced compute time by 7.5% and transferred 29% fewer expert pairs on the fixed workload. Each configuration reproduced all 34,386 compact score fields exactly on each repeat. Between configurations the highest-scoring text token differed at 6 of 521 evaluated positions. The draft proposed different sequences on 11 of the 193 passes. This replay measures the cost of the same inputs and rollback decisions. Use the streaming table above for actual generation speed.

### When to put a missing expert on the CPU

With a [fixed continuation](#timing-the-same-404-token-continuation), every placement rule sees the same input IDs. In the sparse configuration the GPU normally retains newly popular experts before the CPU picks up the remaining work. An experiment let the CPU claim its share first. It chose experts used by the fewest input rows, then the lowest score. Each method started with the same profile and the same post-prompt cache contents. These are means over 193 verification groups per method, excluding pauses and draft time.

| Rule | Target time | CPU rows | Expert pairs copied |
| --- | ---: | ---: | ---: |
| Usual priority, 62% budget | 17.53 ms | 48.7 | 60.4 |
| CPU first, 38% | 17.55 ms | 42.2 | 68.4 |
| CPU first, 50% | 16.73 ms | 65.2 | 50.5 |
| CPU first, 62% | 16.98 ms | 72.8 | 44.2 |
| CPU first, 70% | 17.28 ms | 86.8 | 35.0 |

The 50% rule kept the same top text token at all 521 positions, with small differences in control scores. Using the CPU for a miss while also copying the same weights into the cache took 17.67 ms at 48% and 17.92 ms at 63%. The two paths compete for RAM bandwidth. With actual generation the 50% rule gave mixed results, including different completions. A single trial gave 117.9 tokens/s on the short prompt, 103.8 at 4K, 91.0 at 16K and 177.4 combined across eight streams. It remains an experiment.

**Reading sparse weights across PCIe.** On four different expert down projections at 16% input density, reading columns directly from pinned RAM took 97 µs compared with 286 µs to copy the matrices into VRAM and compute on them. Keeping them resident took 23 µs. The same three cases returned identical values, including at 32% and 100% density.

Across all 193 groups, the CPU-first 50% rule averaged 16.79 ms in a second test with two timed baseline runs. Direct GPU reads for uncached, unpromoted misses gave 16.68 ms. Copying the first projection and waiting until the next use to transfer the second took 17.22 ms. Keeping those second projections in RAM even after reuse took 20.22 ms. The GPU has to compute the first projection before it knows which down columns to read. A full transfer can start earlier and overlap more work.

**Prompt size and VRAM.** Increasing `--batch` from 4,096 to 16,384 while reducing `--hot` from 159 to 129 kept similar startup headroom. The 16K prompt reached its first token in 6.29 s in a single trial. The 4K prompt took 1.69 s and eight-client throughput fell to 156.9 tokens/s. Prefer the smaller allocation when short replies and concurrent clients matter. The largest observed hotspot across these placement and prompt tests was 84 °C.

### Which parts of a decode step still cost time?

A second series of [fixed 4K replays](#timing-the-same-404-token-continuation) separated the effects of draft length, kernel dispatch and expert placement. These experiments used the sparse setup with 159 expert slots per layer. Only the changes explicitly listed in the [optimization guide](optimizations.md) are available at startup.

**Drafting.** The benchmark timed six guesses at each of 1,295 prefixes from the 4K continuation and four short coding, review and structured-output tasks. Median time per proposed token increased from 0.41 to 0.45, 0.57, 0.82 and 1.29 ms as the vocabulary grew from 16,384 through 32,768, 65,536, 131,072 and 262,144. A larger vocabulary can produce a better guess, but every rejected guess also costs a target row. A simulation using the measured verification costs by width and extrapolating widths outside two through five rows favored 65,536 candidates. Searching alternative confidence thresholds on these same examples suggested only about 1% upside. Use actual API timings to compare configurations.

**Kernel order.** A GPU-side expert table let the device start resident work independently of CPU placement. The ordinary schedule took 17.42 ms of target time. Four alternatives took 17.50–17.59 ms. A separate test combined successive writes and reads of the residual streams, taking 16.71–16.76 ms versus 16.68 ms with independent kernels under the CPU-first policy. Both experiments matched all 34,386 compact fields for every alternative. The engine kept its existing kernel order.

**Spare VRAM.** Once prompt processing finishes, most of its temporary space sits idle. A prototype held extra experts there for up to eight decode rows, evicting them before larger batches. Each row below covers two complete replays in opposite orders, excluding pauses. Only the final row changes the CPU assignment rule.

| Extra slots per layer | Target | Draft | Pairs copied per pass | CPU rows per pass |
| --- | ---: | ---: | ---: | ---: |
| 0 | 17.56 ms | 1.53 ms | 60.4 | 48.7 |
| 9 from staging | 17.25 ms | 1.54 ms | 58.8 | 42.3 |
| 16 including prompt workspace | 17.06 ms | 1.53 ms | 57.4 | 37.9 |
| 16 and CPU first at 50% | 16.21 ms | 1.54 ms | 44.4 | 59.0 |

The combined change cut active target and draft time by 7%. All 521 top text IDs matched. Some scores changed as the CPU took different work. Transferring fewer pairs by itself did less than combining that with a better split. The GPU hotspot peaked at 81 °C and the CPU at 69.125 °C.

**Host memory.** With [Linux transparent huge pages](https://docs.kernel.org/admin-guide/mm/transhuge.html) requested only for the process's expert buffers and [HIP host registration](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.1/reference/hip_runtime_api/modules/memory_management.html), Linux reported 44.5 GiB of anonymous huge pages. Mean target time was 17.47 ms with normal placement and 16.72 ms with the 50% CPU-first rule. Those times were within 1% of the usual allocation. The extra memory management code was dropped. No system settings changed.

## Two recurrent state rows per wave

This section describes the earlier two-row implementation. Long prompts now use [four rows per wave](#four-recurrent-state-rows-per-wave).

NemoChonk's gated delta update keeps 128 numbers per state row. Each of the 16 lanes now holds two groups of four numbers, one from each half of a row. Adding their two partial dot products reproduces the first step of the old 32-lane reduction in registers. Two rows can advance independently on the same wave. The kernel reads two consecutive input positions at a time for short sequences and four when the average sequence in the batch has at least 512 inputs. Updates and intermediate checkpoints still follow token order.

Run `cargo run --release --locked --example recurrence` to compare the scalar-time loop, the earlier full-wave two-step method and both half-wave variants. All 17 shapes matched bit for bit in the output, final state and optional intermediate snapshot. At 4,096 positions the full-wave two-step kernel took 3.81 ms and the half-wave four-step kernel took 2.18 ms. The optimized kernels used 100 and 182 vector registers per thread, with no private scratch in the gfx1100 build. Larger windows spilled registers in a separate test.

The control in the model comparison used the same two-step algorithm with one full wave per row, compiled from the shared kernel template. Both used the sparse setup with 159 expert slots per layer, eight workers at 62%, a 4,096-token batch limit, MTP loaded and the same expert histogram. The input was code from the repository's workflow, drafting and HTTP benchmark scripts. Each pass started with the same expert assignments and scores. The table shows median prompt processing time over four runs per method, alternating order in pairs after one warmup per length.

| Prompt tokens | Full wave | Half wave | Full wave excluding pauses | Half wave excluding pauses |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 733.6 ms | 733.3 ms | 733.6 ms | 733.3 ms |
| 1,058 | 837.1 ms | 835.7 ms | 837.1 ms | 835.7 ms |
| 2,048 | 1,064.2 ms | 1,051.3 ms | 1,057.1 ms | 1,049.4 ms |
| 4,096 | 1,736.2 ms | 1,666.7 ms | 1,277.4 ms | 1,237.1 ms |

All 36 final vocabulary vectors matched the corresponding warmup bit for bit. Prompt time at 4K fell by 4.0% including pauses and 3.2% excluding them. At shorter lengths the time spent fetching experts leaves less room for improvement here. GPU hotspot peaked at 79 °C and CPU temperature at 67.625 °C. Swap usage stayed flat.

## Sharing key and value reads across attention heads

The [split attention kernel](../crates/moeon-hip/kernels/split.h) now loads each key and value once for up to four adjacent query heads. It also issues independent value reads together before the dependent sums. With few queries or little history, processing fewer heads together keeps more workgroups available. The selector still supplies the same ordered set of positions. Each head keeps its original dot product and accumulation order.

Run `cargo run --release --locked --example split_attention`. This checks partial value sums, maxima, normalization terms and final outputs against the original implementation. All 14 shapes matched bit for bit, including histories that cross 2,048 positions and a batch of eight different histories. The table shows medians of 19 timings with 15 launches of each kernel pair per timing. These measurements cover the split and reduction kernels on synthetic pages with predetermined indices.

| Queries | Previous tokens | Original | Selected variant |
| ---: | ---: | ---: | ---: |
| 1 | 197 | 53.4 µs | 26.5 µs |
| 1 | 4,096 | 51.1 µs | 34.6 µs |
| 3 | 4,096 | 71.2 µs | 35.4 µs |
| 8 | 4,096 | 188.8 µs | 79.8 µs |
| 3 | 16,380 | 95.9 µs | 39.8 µs |
| 16 | Eight different lengths | 241.5 µs | 77.8 µs |

The [fixed 4K continuation](#timing-the-same-404-token-continuation) test compared the original kernel, two heads, four heads and automatic grouping. Each method ran twice after warmup, reversing the order on the second sweep. With the sparse configuration, the average active time for drafting and target verification together fell from **19.00 to 18.70 ms per group** with automatic grouping. That is a 1.6% reduction across the model. All eight replays matched the 34,386 reference fields and reproduced the draft proposals. Including cooling, the original and selected kernels averaged 19.74 and 19.68 ms per group. The replay peaked at 80 °C GPU and 69.5 °C CPU.

## Adjusting software cooling pauses

`MOEON_JUNCTION_C` sets the [GPU hotspot](https://docs.kernel.org/gpu/amdgpu/thermal.html) target in whole degrees from 65 to 90 °C. In standard mode with the fans running, the defaults are 90 °C for small batches and 86 °C for large prefills. Lower targets keep a 3 °C prefill margin, so `MOEON_JUNCTION_C=84` selects 84 and 81 °C. Large dispatches can run longer between samples. [Fan startup and quiet mode](setup.md#thermal-management) use lower thresholds.

This setting leaves GPU clocks, fan curves, power settings, memory and CPU thresholds alone. Sensor readings can rise above the pause trigger between checks. Moeon stops inference at a GPU reading of 95 °C or a monitored CPU reading of 90 °C. An independent supervisor can stop a test earlier. The initial trials below used external stops of 89 °C GPU and 72 °C CPU.

A first trial at 84 °C used a development build with the grouped attention kernels, 16 extra temporary expert slots per layer, a 50% CPU-first rule during short batches and GPU work queued ahead of the CPU results. The preceding run used the same placement rules with default cooling and the previous split attention kernel. All three continuations matched exactly. These are one-run results and include both changes.

| Prompt | Default generation | Trial generation | Default first token | Trial first token |
| --- | ---: | ---: | ---: | ---: |
| 44 tokens | 123.8 tok/s | 125.1 tok/s | 206 ms | 206 ms |
| 4,096 tokens | 112.4 tok/s | 124.0 tok/s | 1.579 s | 1.356 s |
| 16,360 tokens | 97.2 tok/s | 115.0 tok/s | 6.939 s | 6.255 s |

For the 441-token reply after 4K the total time fell from 5.47 s to 4.88 s. Pauses fell from 0.68 s to 0.14 s, accounting for most of the difference. With pauses subtracted, total request time improved about 1% at 4K and 2.5% at 16K.

All 26 response digests matched, including eight simultaneous streams, and all 12 sanity tests passed. Eight-client throughput went from 161.7 to 172.3 tokens/s combined. With the 84 °C setting the supervisor and server together observed a peak of 87 °C GPU junction, 60 °C edge, 74 °C memory and 69.5 °C CPU. The system kept its 283 W cap and automatic fan profile. Of 5.83 seconds paused during the trial, 4.96 came from large GPU batches and 0.84 from CPU pacing. This is a local tuning option. Retest the complete workload when changing the threshold.

The trial server also handled the [two-client workflow](agents.md#two-clients-using-normal-gpu-pacing). All 36 turns passed with 82.3% prefix reuse across three runs. Completion times were 5.17, 3.23 and 2.67 s, including 1.37, 0.37 and 0.02 s of cooling respectively. The CPU reached 69.625 °C during this extra test. The larger gain in single-stream generation did not carry over to the median two-client time.

## Which layers benefit from more VRAM?

The [404-token replay](#timing-the-same-404-token-continuation) used eight AVX2 workers, the single-copy sparse layout, 159 permanent places per layer and temporary places for 16 more. Each replay restored the same cache and recurrent state after a 4,096-token prompt. Each sweep timed 193 groups. The table includes drafting and verification, excluding the deliberate cooling breaks between groups. The CPU percentage applies only to missing experts during short batches. The CPU takes the experts with the fewest routed rows first, then the lowest recent frequency. A copied expert can process several rows.

| Share of missing experts on CPU | Pairs copied per group | CPU rows per group | Active time per group |
| ---: | ---: | ---: | ---: |
| 0% | 94.9 | 0 | 21.60 ms |
| 25% | 69.8 | 26.4 | 19.19 ms |
| 38% | 60.5 | 36.7 | 18.13 ms |
| 50% | 44.4 | 59.0 | 17.44 ms |
| 62% | 39.2 | 65.4 | 17.59 ms |
| 75% | 24.7 | 94.7 | 18.19 ms |
| 100% | 0 | 286.7 | 27.45 ms |

The 50% result averages two sweeps. The others have one sweep each. In the 100% experiment all misses went to RAM and the engine never inserted new experts into the cache. Four draft proposals diverged in that experiment. The replay still fed in the recorded proposals so each row above measures the same work. The winning text token matched on all 521 verification positions in every sweep. Changing which processor handles an expert does change some scores, and a close choice can still change an entire generated response.

At 50%, the first six routed layers accounted for 22.1 of the 44.4 average transfers per group. These layers took about 704 µs each from route availability to the next layer's routes, versus 409 µs for the later layers with a following route. Giving every layer an equal number of extra slots leaves much of the cost concentrated early in the model.

Two other experiments helped rule out changes.

- On the 5700X, six to eight workers averaged 17.31–17.42 ms per group over 12 sweeps without the per-layer tracing. Pinning workers to individual physical cores or their SMT siblings made little difference. All 34,386 compact score fields matched every time. Moeon kept normal OS scheduling.
- [Speculative prefetch](https://arxiv.org/abs/2510.10302) into a staging buffer was slower. Predicting from either side of the previous attention block made only 48–59% of the transfers useful. Across eight schedules the best took 18.42 ms per group versus 17.92 ms with demand loading in the same experiment. This particular test ran without the 16 temporary slots. All score fields matched. The extra prediction pass was slower, so the engine kept demand loading.

The three experiments peaked at or below 83 °C GPU junction and 69.625 °C CPU. The supervisor recorded no increase in swap usage.

## Starting after an idle period

In one 4K cold start the external supervisor stopped the process during prefill. The hotspot had reached the supervisor's 82 °C check before the fan tachometer reported rotation. The last logged frame was 79 °C. Both the automatic fan profile and the 283 W cap were still active. The run produced no timing result.

That retry capped the pause thresholds at 69 °C for large batches and 72 °C for short passes while the fan was stationary or its speed unavailable. The [current startup limits](setup.md#thermal-management) are 72 °C and 74 °C respectively. The engine checks more often while the fan is stationary. A lower user setting still applies. As soon as rotation is reported, the normal thresholds apply again.

On the retry, the first logged nonzero speed was 251 RPM at 67 °C. The highest logged junction sample before spin-up was 68 °C.

## Keeping sparse results independent of cache placement

A repeated GPU-only run on the sparse MXFP4 path exposed a numerical issue. The engine used the number of GPU jobs in each ready or waiting group to select a down-projection reduction. A warm cache changes the size of those groups. For identical input, individual routes could switch between one accumulator and eight partial sums. Small rounding differences can compound across layers and change subsequent drafts.

The test compared starting a prompt twice on the same loaded model. **44 of 162 results differed** even with temporary slots disabled both times. Using the original input batch size for both groups removed that dependence. Batches of 16 or fewer rows have at most 160 routes, which fit the split reduction. Larger batches always use the direct reduction for vector jobs.

After the fix, the GPU-only comparison with temporary storage off and then on matched **24,117,248 full vocabulary scores and 280 draft IDs bit for bit**. The test switched between 1–8 and 9–4,096 rows, crossed the sparse attention threshold, resized the cache, ran decoding inside a suspended prompt and finished with eight parallel lanes. GPU hotspot peaked at 84 °C and the CPU at 68.625 °C. These guarantees concern identical batching and GPU execution. Changing the batch shape or moving reductions between AVX2 and HIP can still change their rounding.

## Using idle prefill memory for decoding

With `MOEON_DECODE_CACHE=1`, the engine stores complete expert pairs in the unused ends of prefill buffers. Target and draft attention lay out projections for the actual row count. The engine reserves space for every active route and bounds each stripe of attention scores and expert activations. No extra VRAM allocation is needed.

The tuned 4,096-row configuration with a 65,536-token context can lend 341 slots during decoding. Of these, 278 stay available for prompt additions of up to 256 rows, such as a tool result. The remaining 63 include spare transfer space and are available only for batches of up to eight rows. With a batch limit above 4,096, the shared portion instead accommodates up to 4,096 rows. Larger calls reclaim all slots before writing to the buffers.

Shrinking or restoring the permanent cache preserves valid temporary assignments. A nested forward pass borrows nothing while a suspended prompt owns the residual streams. The engine checks the workspace again on resume.

Allocation follows the routing histogram. For each layer the engine estimates how much of its traffic would remain uncached with the available spaces. It repeatedly assigns the next place to the layer with the highest remaining fraction. Between transitions it uses the usual online replacement policy. The split adapts to a new prompt without hard-coding layer IDs or requiring a saved profile.

For sparse offload, `MOEON_DECODE_CPU_SHARE=50` gives the CPU first choice of half the missing experts during batches of up to eight rows. It favors experts used by just one token and then those with a lower recent score. In standard mode the GPU queues its remaining expert work before the CPU calculates its part. This can hide more CPU time behind the weight transfers and the two GPU projections. This option needs CPU workers and `MOEON_SPARSE_EXPERTS=1`. A stable CPU schedule takes precedence. Large batches continue using `MOEON_CPU_SHARE`.

A paired experiment redistributed 448 temporary slots on top of 159 permanent slots per layer. The [fixed 4K replay](#timing-the-same-404-token-continuation) used the same 50% CPU policy throughout. Each split ran twice after warmup, in reverse order on the second sweep. The uneven split was calculated from the scores available after prefill.

| Placement | Weight pairs transferred per group | CPU expert rows | Draft and verification time | With engine pauses |
| --- | ---: | ---: | ---: | ---: |
| 16 places for every layer | 44.40 | 59.02 | 17.47 ms | 17.49 ms |
| Assigned by uncached fraction | 41.31 | 55.82 | 16.87 ms | 16.95 ms |

This reduced transfers by 7.0% and active time by 3.5%. The draft IDs and best text IDs held for all 193 groups and 521 verification positions. Scores can differ when a route changes processors.

### Keeping experts across tool replies

One process tested the previous 230 temporary slots against 341, restoring the initial cache between runs. Both layouts used eight CPU workers, automatic placement, a local profile, a 4,096-row workspace and a Q8_0 MTP head. Rates below exclude prefill and cooling pauses.

| Fixed continuation | Previous layout | Two tiers | Weight pairs transferred |
| --- | ---: | ---: | ---: |
| 4K prompt, 404 tokens, `--hot 176` | 134.91 tok/s | 136.46 tok/s | 31.0 → 29.3 per step |
| Eight files, 113 steps per file, `--hot 171` | 231.04 tok/s | 236.71 tok/s | 21,101 → 20,441 total |

The [single-stream replay](#timing-the-same-404-token-continuation) used three runs per layout. Median time per step including drafting fell from 15.516 to 15.340 ms. The replay checked all 521 verification positions against a fresh reference from the previous layout. Both layouts used the recorded verification inputs, even when the current draft differed from the recording in 13 of 193 groups. The eight-file figures average two runs per layout in opposite order. The first run served as the reference for all 904 positions.

The winning text token stayed the same at every position. With mixed CPU and GPU execution, the largest absolute differences among retained scores were 0.151 for one stream and 0.00264 for eight. Moving a route between processors changes the accumulation order. Free generation can diverge.

To isolate memory reuse, run the following checks with the real model and optional MTP head. They compare full GPU scores with borrowing off and on, including nested passes, intermediate checkpoints, cache shrinkage and restoration.

```sh
unset MOEON_CPU_WORKERS
MOEON_SPARSE_EXPERTS=1 MOEON_BATCH=4096 cargo run --release --locked --example workspace
MOEON_SPARSE_EXPERTS=1 MOEON_BATCH=16384 cargo run --release --locked --example workspace
```

The 4K check used 159 permanent slots per layer on average and could lend 341 temporary slots. The 16K check used 135 and could lend 1,121. Each check matched all 28,049,408 logits bit for bit and all 296 proposed token IDs with the Q8_0 draft loaded.

### First API and tool checks with shared workspace

The first live trial enabled the workspace and 50% short CPU share together. It used the 4,096-token workspace, 159 permanent places per layer, eight CPU workers, a 62% prefill budget, adaptive MTP, the sparse expert layout and an 84 °C hotspot setting. All 12 sanity tests passed. Compared with the preceding development build that shared the spare space equally, 15 of 18 individual response digests and six of eight concurrent digests matched. The three timed chat continuations changed. The [fixed replay](#using-idle-prefill-memory-for-decoding) gives a better estimate of the placement benefit than comparing the time to generate different answers.

| Fresh tokens | First token | Generation |
| ---: | ---: | ---: |
| 44 | 207 ms | 126.7 tok/s |
| 4,096 | 1.344 s | 126.9 tok/s |
| 16,360 | 6.050 s | 112.7 tok/s |

Eight simultaneous clients completed 1,024 tokens at 193.7 tokens/s combined, including 0.27 s of cooling. A separate six-burst test compared the defaults with two alternatives. One disabled both proposal types and the other forced one neural draft per lane. With neural drafts, the engine needed 87–88 passes instead of 128, but the wider passes took more time each. Excluding cooling, the two runs with forced drafts yielded 174–179 tokens/s versus 200–225 tokens/s with the default. Eight-lane neural drafts stayed off by default.

The [two-client tool loop](agents.md#two-clients-using-normal-gpu-pacing) passed 36/36 turns with 82.3% prefix reuse. The three times were 4.21, 2.87 and 2.66 seconds. A real Pi session retrieved the expected phrase from a local file, and a real Hermes session called the local verification tool with the required argument and reported its answer on the second request. Across the benchmark and subsequent checks on the same server, GPU junction reached 86 °C, the CPU reached 69.75 °C and swap did not grow.

### Let the driver wake the prefill thread

With CPU pacing and blocking HIP events enabled, the engine can wait directly on the event protecting a temperature check. Previously it polled the event, sleeping 100 to 600 microseconds between queries. Those sleeps can outlast the remaining GPU work. Quiet mode and nonblocking events still use the polling path. No temperature check was removed.

Each pass used fixed inputs and started with the same expert placement. Two timed repetitions ran in opposite orders after warmup. Every full vocabulary score matched at all three lengths. Times are means in milliseconds.

| Prompt tokens | Polling | Blocking | Polling excluding pauses | Blocking excluding pauses |
| ---: | ---: | ---: | ---: | ---: |
| 1,058 | 835.4 | 814.1 | 835.4 | 814.1 |
| 2,048 | 1,049.3 | 1,029.8 | 1,049.3 | 1,029.8 |
| 4,096 | 1,521.2 | 1,490.8 | 1,262.1 | 1,173.2 |

The 4K row included 259 and 318 ms of cooling respectively. Across the sweep of wait intervals and matrix tiles, GPU hotspot peaked at 84 °C and CPU temperature at 68.125 °C. These are isolated prefill measurements, so use HTTP latency for user-visible comparisons. An alternative square matrix tile lost at both longer lengths.

### Experiments with background copies

The test replayed the same 193 verification groups from a 404-token response with 448 temporary expert slots. Assigning all misses to CPU when there were at most two and copying newly admitted weights concurrently changed active time per group from 16.89 to 16.77 ms including drafting. At thresholds of four or six, this rose to 17.21 and 17.77 ms. Skipping transfers for experts denied a cache slot also saved less than 1% in this test. All text winners agreed. Moeon kept the original policy.

### Reuse sparse columns on the 5700X

A nonzero feature of an expert's second matrix occupies one 64-byte cache line across 128 output rows. The AVX2 kernel handles 32 rows at a time. Previously it walked all 128 blocks before revisiting the same lines for the next group of 32 rows. Now it walks 16 blocks at a time, prefetches six blocks ahead on the first group and builds the exact-zero masks with AVX2. Each output row retains its original summation order.

The benchmark rotated 18 settings through the same 193 verification groups from the 4K continuation. Each setting saw each group once, after a warmup replay. All 34,386 recorded fields per replay matched. The chosen variant lowered the mean active time of a target pass from 15.346 to 15.211 ms, a 0.9% saving. The median paired saving was 82 microseconds. The mean CPU work per routed layer with host jobs fell from 283 to 276 microseconds. Changing the first projection's work granularity alone had little effect. The hotspot peaked at 81 °C and the CPU at 69.375 °C.

A separate experiment captured two repeated sequences of kernels with [HIP graphs](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.1/doxygen/html/hip__runtime__api_8h_source.html). Model inputs, expert transfers and CPU assignments stayed fixed. Each setting ran twice in opposite orders after a warmup. Capturing the recurrent attention and shared FFN, the router or both took 17.39, 17.50 and 17.46 ms per group respectively, versus 16.84 ms for ordinary launches. This comparison includes draft time and excludes cooling pauses. All recorded fields matched. Moeon kept ordinary launches. The result says little about capturing an entire pass.

### Sharing prefill across the 5700X and 7900 XTX

The old policy mostly used the CPU for experts with just one or two tokens. Longer prompts send more than two tokens to most experts, so a lot of cold weights crossed PCIe. The new policy sorts misses by group size and then by recency score. It charges one transfer plus a length-dependent cost per row against the original transfer budget. It can assign up to twelve rows per cold expert to the CPU. AVX2 workers reuse each unpacked first projection across up to four input rows and keep the original summation order. Above 2,048 input tokens they start while the GPU is running attention. A fence protects the inputs. The host joins the workers before merging results.

`MOEON_PREFILL_CPU_ROWS` limits the total CPU rows per routed layer, from 0 (off) to 512. This trial covered 64 to 4,096 rows with host workers and sparse projections enabled. Subsequent work extended the policy to [shorter batches](#short-additions-to-tool-conversations) and [batches above 4K](#cpu-experts-above-4k). Stable placement and GPU-only requests bypass the new policy. The budget was tuned with eight workers. Start lower on a smaller host.

| Fresh tokens | Previous time in ms | Selected trial in ms | Saved |
| ---: | ---: | ---: | ---: |
| 128 | 382.8 | 297.4 | 22% |
| 256 | 553.5 | 401.2 | 28% |
| 512 | 711.0 | 503.2 | 29% |
| 1,058 | 816.8 | 644.0 | 21% |
| 2,048 | 1,030.6 | 837.6 | 19% |

These are isolated prefill trials on one synthetic input per length, with a warmup and two timed passes in reverse order. The sweeps varied the per-row charge and row cap. All 85 passes chose the same top token. Changes to assignment can change the scores, by up to 1.25 in these tests. Reusing the first projection and starting workers earlier preserved scores when placement was unchanged. In a separate 4,096-token trial, overlapping CPU work with attention took 1,159 ms against 1,413 ms using the original assignment. That trial used a fixed cap of 384 rows. The live configuration also checks the transfer budget.

### Streaming with the prefill workers

[Three rounds](results/prefill-workers.json) on [ef0e009](https://github.com/tuukka-miettinen/moeon/commit/ef0e009) used the original Uncensored MXFP4_MOE and the Q8_0 draft. Follow the [standard setup](#standard-mode-on-the-radeon-rx-7900-xtx) for model paths, build and expert profile. This configuration targets short tool loops on a free 24 GiB GPU and an eight-core 5700X. The GPU had 1.47 GiB free after startup. More active context can reduce the expert cache.

```sh
unset MOEON_QUIET MOEON_REFERENCE MOEON_CPU_STABLE
MOEON_SPARSE_EXPERTS=1 MOEON_CPU_WORKERS=8 MOEON_CPU_SHARE=62 \
  MOEON_PREFILL_CPU_ROWS=384 MOEON_DECODE_CACHE=1 MOEON_DECODE_CPU_SHARE=50 \
  MOEON_MTP_VOCAB=65536 MOEON_MTP_ADAPTIVE=1 \
  MOEON_JUNCTION_C=84 MOEON_BLOCKING_SYNC=1 MOEON_CPU_PACING=1 \
  target/release/moeon serve nemochonk --port 8080 --batch 4096 --hot 159 --cache-mib 512
```

| Median across three runs | [Earlier sparse configuration](#streaming-with-sparse-projections) | Updated configuration |
| --- | ---: | ---: |
| 1,058 fresh code tokens, first token | 802 ms | 632 ms |
| Short generation | 107.8 tok/s | 127.6 tok/s |
| 4,096 fresh tokens, first token | 1.65 s | 1.13 s |
| 4,096 fresh tokens, generation | 99.5 tok/s | 123.1 tok/s |
| 16,360 fresh tokens, first token | 7.35 s | 5.80 s |
| 16,360 fresh tokens, generation | 91.9 tok/s | 118.8 tok/s |
| Eight clients combined, including prefill | 181.9 tok/s | 154.1 tok/s |

This comparison includes all the intervening engine changes and the higher GPU pacing threshold. It cannot attribute the gains to one setting. All twelve checks passed. The three 4K completions contained 396, 390 and 451 tokens. Answer and reasoning hashes matched the earlier run on 20 of 26 sequential prompts and 17 of 24 concurrent requests. All six 4K and 16K performance responses changed. Use the fixed replay for comparisons on identical tokens.

Eight clients finished 1,024 tokens per burst at 146.8, 173.6 and 154.1 tok/s. The median time spent in cooling pauses grew from 0.18 to 2.07 s. Subtracting the pauses gives 188 versus 224 tok/s. That diagnostic points to a CPU thermal bottleneck. Use the wall-clock results to plan throughput.

Both clients completed the [six-turn tool workflow](agents.md#two-clients-using-normal-gpu-pacing) in each of three trials. Wall times were 3.50, 2.70 and 2.58 s and 82.3% of input tokens were cached. Pi read the expected phrase and Hermes called the local verification tool with the expected argument. These checks used real clients in isolated sessions. The hotspot peaked at 85 °C and the CPU reached 69.5 °C. There was no swap growth.

### Sampling without sorting an entire vocabulary

A sampled answer can use all 262,144 target scores. The earlier CPU path scanned every score more than once, sorted the candidates and accumulated their probability mass. The ranking now packs the score order and token ID into one 64-bit key. Groups of 32 comparisons produce bit masks. The compiler can vectorize the peak, mask and non-finite checks on AVX2. A narrow top-k search retries when it cannot supply enough candidates. Greedy selection keeps the original control-token and first-occurrence tie rules.

For a sorted list, the largest unnormalized probability is one. An addition strictly smaller than half the spacing at one cannot increase a running float32 sum of at least one. At the proposed cutoff, the sampler verifies that the next lower score meets that condition. Skipping those entries preserves the accumulated mass. Sequential subtraction can still leave a small residual. In that case the sampler retries with the full tail and the same random draw. No target logits or model weights are requantized.

| Settings | Previous mean time | New mean time |
| --- | ---: | ---: |
| Temperature 0.6, top-p 0.95 | 285 µs | 33 µs |
| Temperature 0.8, top-k 40, top-p 0.9 | 350 µs | 46 µs |
| Temperature 1, unrestricted | 2,442 µs | 45 µs |
| Temperature 1.3, top-p 0.95 | 6,442 µs | 179 µs |

These timings cover token choice on 192 positions per setting. The test captured the scores on synthetic coding prompts and rotated the method order on each position. The separate full-vocabulary finite check took about 18 µs instead of 116 µs. Temperature 2.0 with top-p 0.85 is a heavier case. A standalone CPU test reached its own 70 °C stop. A repeat in three groups of 75 rows peaked at 65.75 °C. All 2,145 comparisons across eleven settings produced the original token. The compact greedy path already reduces scores on the GPU and sees little benefit.

### Nonzero temperatures over HTTP

Two short synthetic coding prompts ran twice at each of three temperatures, once per build. Both builds used explicit seeds so that only GPU experts were eligible. Each response reached the 96-token cap. The [paired timings](results/sampling.json) include the initial requests and warm repeats. The rate is the total number of tokens after the first token divided by their combined decode time. It includes thermal stalls.

| Temperature | Previous | Faster sampler and validation | Change |
| ---: | ---: | ---: | ---: |
| 0.6 | 91.10 tok/s | 95.65 tok/s | +5% |
| 1.0 | 56.37 tok/s | 62.47 tok/s | +11% |
| 1.3 | 35.88 tok/s | 44.61 tok/s | +24% |

The full response digests matched on all 12 requests. One initial temperature 1 review took 2.63 seconds of generation compared with 2.25 previously. These small samples include variation from cache placement and cooling. The [isolated CPU test](#sampling-without-sorting-an-entire-vocabulary) is better for measuring just the sampler.

The greedy suite matched the previous build on all 26 sequential and 24 concurrent response hashes, including 12 passing checks. Three rounds gave a median 124.0 tok/s after 4K. Time to first token was 1.36 s versus 1.13 s earlier, with 0.24 s versus 0.02 s of cooling over the entire 4K request. The two simulated agents completed 36 of 36 turns, and the real Pi and Hermes clients again retrieved the expected results.

### Thread placement under eight simultaneous requests

After the seeded tests, ten fresh bursts each produced 1,024 tokens from eight clients. The benchmark rotated five CPU placements and repeated them in reverse order. The unpinned runs gave 162 and 151 tok/s. Pinning one AVX2 worker to each physical core gave 194 and 169 tok/s. The difference shrank after subtracting cooling pauses, and the number of transfers varied with the prompt. After subtracting pauses the second unpinned run reached 232 tok/s versus 231 for the second pinned run. Reserving one core for the HIP submission thread and putting two workers together on another core gave 173 and 128 tok/s. The OS still controls CPU affinity. Across all checks the GPU junction reached 87 °C, the CPU reached 70.375 °C and swap usage did not grow.

### Comparing seeded replies between builds

Start the local server with the same model, profile and settings on each build. Use a fresh process for each report if you want to compare an initial request with an empty prefix cache. Leave the server idle between calls.

```sh
python3 tools/sampling.py --rounds 2 --tokens 96 > before.json
# Start the second build, then repeat with the same options.
python3 tools/sampling.py --rounds 2 --tokens 96 --compare before.json > after.json
```

The [benchmark](../tools/sampling.py) sends two coding prompts at temperatures 0.6, 1.0 and 1.3. It fixes a seed per temperature, disables lookup and asks for no reasoning. Each report includes per-request timings, cache and token counts, cooling time, and a hash of the complete message. The comparison lists any changed replies by trial, prompt, temperature and seed. Report changes alongside speed because a different reply can have a different cost. The tool discards generated text and never executes it.

### CPU share and PCIe traffic with eight sessions

Each of eight lanes replayed a different source file. Each round restored the same cache, processed the first 192 tokens in every file, and then consumed 98 fixed tokens per lane. The table counts only those 784 decode rows. The last column subtracts measured cooling pauses. This is a fixed-input experiment with no drafting.

| CPU share of missing experts | Full pairs transferred | Host rows | Wall tok/s | Active tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 0 rows on CPU | 43,572 | 0 | 48.6 | 121.7 |
| 22% | 33,932 | 9,662 | 61.3 | 150.0 |
| 34% | 28,942 | 14,680 | 82.9 | 171.2 |
| 42% | 25,290 | 18,384 | 129.1 | 191.7 |
| 50% | 21,212 | 22,594 | 196.7 | 213.4 |
| 58% | 18,449 | 25,514 | 213.0 | 214.6 |
| 68% | 14,141 | 30,162 | 206.1 | 206.1 |

The first 50% baseline and the repeat took 3.67 and 3.69 s of active time. Cooling added 0.31 and 0.89 s. The zero-host run used a 1% quota that rounded down in every layer. It spent 9.68 s paused and 6.44 s active. Total process CPU time fell from 25.9 to 13.2 core-seconds but a small number of threads remained busy with transfers. All 784 text winners agreed across the entire sweep. Some control scores changed by up to 0.121. Peak CPU temperature was 69.625 °C and GPU junction reached 81 °C.

### Repeating the eight-session CPU comparison

A longer replay used 113 decode tokens per source file and tested the six settings in both orders. Each line shows the total per round for transfers and CPU rows. Rates pool 1,808 decoded tokens over the two runs. Cooling time is the average per round. The eight-worker host and GPU used the [prefill worker configuration](#streaming-with-the-prefill-workers).

| CPU share | Pairs copied | CPU rows | Wall tok/s | Active tok/s | Cooling per round |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50% | 24,063 | 25,659 | 203.1 | 217.1 | 288 ms |
| 54% | 22,909 | 26,867 | 210.8 | 218.4 | 149 ms |
| 56% | 21,917 | 27,918 | 218.6 | 218.6 | 0 ms |
| 58% | 20,928 | 28,939 | 218.1 | 218.3 | 2 ms |
| 60% | 19,979 | 29,930 | 217.2 | 217.3 | 2 ms |
| 64% | 17,971 | 32,080 | 213.2 | 213.5 | 5 ms |

The largest difference between 50% and 56% was cooling. The second 50% run paused for 577 ms and the first one did not pause. The difference in active throughput was under 1%. With the higher CPU fraction the workers did more rows, fewer weights crossed PCIe and the wall time varied less. All 904 top text choices matched in each round. Some scores changed by up to 0.121. CPU temperature reached 69.5 °C and GPU hotspot reached 83 °C. These fixed inputs isolate placement and skip the additional variability of eight HTTP clients arriving and finishing at different times.

### CPU scheduling at small batch sizes

In a separate experiment the host computed both projections of each expert before proceeding to the next one. The experiment rotated ten schedules through 73 fixed steps of eight lanes. Every schedule processed each step once. Running all first projections in blocks of 64 rows, then splitting active columns over the workers, remained fastest at 38.53 ms per step. Handling each expert independently with both projections parallel took 38.72 to 38.74 ms. Giving each second projection to one worker took 39.08 to 40.37 ms. Every schedule matched the original 38,544 compact score fields. Moeon kept the original CPU schedule.

### Fewer submissions for host-to-device transfers

A single MXFP4 expert pair occupies 3,342,336 bytes. On this system the dedicated copy engine moved one pair from pinned RAM in 130 µs. A trial HIP kernel assigned 4 to 816 thread blocks per pair and moved up to six pairs per launch. In a separate transfer-only benchmark the kernels reached 28.0 GB/s for 32 pairs compared with 26.5 GB/s for the ordinary copy stream. At one pair they took 147 to 148 µs.

The kernel and model contend for GPU resources. In an eight-session replay with 64 fixed decode steps, the regular transfer stream delivered 205 active tokens/s in two runs. Seven kernel configurations delivered 151 to 164 active tokens/s. Each trial made exactly 14,662 transfers and returned the same 33,792 compact score fields. The GPU hotspot peaked at 80 °C and the CPU at 69.625 °C. Moeon kept the copy stream.

A separate test used [HIP 7.1 batch copies](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.1/reference/hip_runtime_api/modules/memory_management.html) on 1, 2, 4, 8, 16 and 32 disjoint pairs, verifying each destination byte. Sending a batch of 16 took 2.04 ms versus 2.22 ms, while 1 to 8 and 32 pairs were within 1% in elapsed time. The submission cost of two transfers rose from 2.9 to 4.8 µs. The isolated results did not justify adding a new runtime dependency.

### Overlapping CPU and GPU work on larger prompts

The same ordering change was less useful on large inputs. The comparison covered six schedules on 1,058, 2,048 and 4,096 tokens, including queueing cold GPU experts while the CPU was still working. All 39 passes matched the top token for their input. Full scores matched when CPU assignment stayed fixed. On the 4,096-token case, the existing schedule took 1,120 ms of active time. Queueing more GPU work in parallel took 1,128 ms. Starting the CPU after attention increased that to 1,182 ms. The large-prompt path still starts CPU work during attention.

A separate test covered 14 matrix kernels based on [AMD's RDNA GEMM discussion](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html), using 256 or 512 threads, one or two shared buffers and 16 to 64 values per contraction step. Six shapes matched all output bits with FP32 accumulators. The existing dispatch won five shapes. The best new kernel on 4,096 by 3,072 by 4,608 reached 84.1 TFLOP/s including packing, compared with 82.7. The dispatch stayed unchanged.

### Letting the CPU finish small groups of misses

The same [404-token continuation](#timing-the-same-404-token-continuation) ran with the newer prefill workers and shared decode workspace. Each condition used 193 fixed verification groups with 521 input rows. When a layer missed only a few distinct experts, the experimental policy assigned them all to the CPU. Above that threshold the CPU still took 50% of misses, rounded to the nearest whole expert. This changes which experts get promoted. Means exclude the neural draft and cooling time.

| All-CPU cutoff | Target time | Pairs transferred | CPU rows |
| ---: | ---: | ---: | ---: |
| 0 | 15.27 ms | 41.25 | 55.65 |
| 2 | 15.11 ms | 37.52 | 63.48 |
| 3 | 14.99 ms | 34.67 | 71.17 |
| 4 | 15.24 ms | 30.38 | 83.53 |
| 5 | 15.46 ms | 26.30 | 96.33 |

The baseline ran first and last. With a cutoff of three, the largest score difference from the baseline was 0.0028. All 521 top text choices matched in all 15 timed passes, including nine other placement rules. The draft's suggestions differed from the saved plan on 11 of the baseline groups, so this test isolates target speed. Live generation can follow a different path. Peak CPU temperature was 69 °C and GPU hotspot reached 81 °C.

### Short additions to tool conversations

A cached tool turn can still add a few dozen tokens. Moeon now transfers experts for these additions ahead of attention and queues the GPU work before computing CPU rows. The prefill budget now covers 9 to 63 inputs too. On 24 to 63 inputs it assigns somewhat fewer rows to the CPU because the GPU uses vector kernels until the 64th token.

| New tokens | Prior ms | Selected ms |
| ---: | ---: | ---: |
| 9 | 62.9 | 58.6 |
| 16 | 84.5 | 80.6 |
| 24 | 106.5 | 102.6 |
| 44 | 152.0 | 145.2 |
| 63 | 196.5 | 187.8 |
| 80 | 218.6 | 214.3 |
| 113 | 277.4 | 270.6 |

Each row compares two timings in opposite orders after a warmup. Across 133 passes the top token stayed the same on each input. Changing the CPU assignment changed final scores by at most 0.0011 for the settings shown. The 80 and 113 token cases kept their CPU assignments and matched all final scores. A separate 105-pass sweep checked staging, the order of CPU and GPU submissions, and earlier matrix launches. It also kept every top token. Results use the original model and the [prefill worker configuration](#streaming-with-the-prefill-workers).

### Issuing several sparse reads per wave

A wave knows which of its 32 input features are active from a single bit mask. It used to fetch one 64-byte column, multiply, and then start the next fetch. It now issues up to eight independent reads before consuming the values in the original order. This can hide memory latency without moving inactive columns or changing the sum. The two-row Q8 kernels also reuse activations for output projections from 1,536 and 4,096 to 3,072 features.

At 16% input density the sparse projection and reduction took 13.9 µs for one expert instead of 17.1, 19.3 µs for ten instead of 26.5, and 34.6 µs for twenty instead of 48.7. The test swept 20 variants over twelve combinations of batch size and density, including fully dense and all-zero input. Each variant matched the previous output bits.

The end-to-end effect is smaller because attention, CPUs and transfers run concurrently. In a separate [fixed continuation](#timing-the-same-404-token-continuation) with unchanged placement the two baseline trials averaged 15.24 ms per verification. The sparse change alone averaged 15.14 ms. Reusing the two-row projections alone took 15.09 ms. Both together took 14.97 ms in one run. All 14 trials matched all 34,386 compact score fields. Timings exclude cooling and the separate draft pass. The GPU hotspot peaked at 79 °C and CPU at 69.125 °C.

### Automatic placement for one or more agents

With sparse experts and CPU workers enabled, set `MOEON_DECODE_CPU_SHARE=auto` to try the two measured rules together. Up to five sessions use the CPU for groups of one to three missing experts per layer and half of larger groups, rounding up. At six or more sessions the CPU takes 56%, rounded to the nearest whole expert. This keeps transfer overhead low when agents use different experts at the same time. Pairs used by several rows have lower priority for the CPU.

An integer from 1 to 100 retains the fixed percentage for all session counts. Zero still disables CPU-first placement. These rules apply to batches of up to eight rows. Stable placement and GPU-only requests bypass the CPU-first rules. Changing placement may affect scores and subsequent text.

### One launch for the RX 7900 XTX and a Ryzen with AVX2

For an eight-core Ryzen with k10temp, set `MOEON_MODEL` and the optional `MOEON_MTP` and `MOEON_EXPERT_PROFILE` paths as in the [standard setup](#standard-mode-on-the-radeon-rx-7900-xtx). Run [the launch script](../examples/xtx-avx2.sh) from the repository root after a release build.

```sh
sh examples/xtx-avx2.sh --port 8080
```

The script selects eight CPU workers, sparse experts, automatic decode placement, CPU prefill, extra decode cache, blocking waits, CPU pacing and adaptive drafts. It leaves GPU temperature settings alone. All its defaults accept environment overrides. For example, `MOEON_HOT=144 MOEON_CPU_WORKERS=6 sh examples/xtx-avx2.sh` reserves less space for experts and uses fewer workers. Use `MOEON_BATCH`, `MOEON_HOT` and `MOEON_CACHE_MIB` to change the three CLI settings supplied by the script. Other server flags pass through directly.

The [more recent HTTP results](#http-and-agent-results-on-3f54b1e) use the current 176-slot average. The earlier [three rounds](results/auto-placement.json) on [cea92d2](https://github.com/tuukka-miettinen/moeon/commit/cea92d2) used `--hot 159`, a local expert profile, the matching Q8_0 MTP head and an explicit `MOEON_JUNCTION_C=84` on the test host. The baseline was [101b40d](https://github.com/tuukka-miettinen/moeon/commit/101b40d) with fixed 50% decode placement. The new build also groups sparse weight reads, adjusts two-row projections and starts CPU assistance on shorter tool results. The table shows medians including cooling.

| Measurement | Previous | Updated |
| --- | ---: | ---: |
| 1,058 fresh code tokens, first token | 624 ms | 627 ms |
| 44 fresh tokens, generation | 125.6 tok/s | 133.2 tok/s |
| 4,096 fresh tokens, first token | 1.36 s | 1.24 s |
| 4,096 fresh tokens, generation | 124.0 tok/s | 128.8 tok/s |
| 16,360 fresh tokens, first token | 5.97 s | 5.82 s |
| 16,360 fresh tokens, generation | 119.3 tok/s | 123.4 tok/s |
| Eight clients combined, including prompts | 145.5 tok/s | 156.9 tok/s |

Seven of the 26 sequential message hashes and ten of the 24 packed hashes changed. The 4K replies all ended normally, with 358, 393 and 353 tokens. Median time to finish fell from 4.47 to 4.11 seconds. At 16K all three replies hit the 512-token cap. Median time to finish rose from 9.64 to 9.94 seconds, even with faster generation. Use the [fixed replay](#issuing-several-sparse-reads-per-wave) to separate kernel changes from output length and CPU placement.

The 12 functional checks passed. In three pairs of simulated editing sessions all 36 turns passed, reusing 82.3% of prompt tokens. Each pair took 3.35, 2.53 and 2.45 seconds respectively. The real Pi file read and Hermes tool round trip both returned the expected phrase. Running the seeded test twice with one round and 32 tokens matched all six complete messages on the same server.

### How far to draft for a tool call

The test started with one simulated agent running a six-turn read, edit and test loop. It then measured two simultaneous agents doing the same tasks with different tool schemas. Each configuration ran twice per client count, in forward and reverse order, with fresh task markers. All 204 turns returned the expected answers, tool names and arguments. These timings include cooling. They are sensitive to the order in which the prompt and expert caches warm up.

| Q8_0 guesses allowed per pass | One agent | Two agents | Target passes for two |
| --- | ---: | ---: | ---: |
| No MTP, keep lookup | — | 2.55 s | 84 |
| 1 | 1.47 s | 2.41 s | 64 |
| 2 | 1.31 s | 2.33 s | 54 |
| 3 | 1.28 s | 2.36 s | 50 |
| 4 | 1.28 s | 2.43 s | 48 |
| Automatic | 1.33 s | 2.59 s | 61 |

The second automatic run took 1.23 s alone and 2.39 s with two agents. Drafting further reduced the number of passes but added work to each. In this build automatic depth follows confidence when only one agent is decoding, proposes one token for two agents and skips neural guesses at three or more. For an explicit comparison send `moeon_mtp_depth` in the request and keep lookup enabled.

In another six bursts of eight agents, each request produced 128 tokens. With automatic speculation the two bursts ran at 206.4 and 182.2 tok/s. Turning off lookup and MTP gave 217.7 and 189.5. Forcing a one-token neural draft cut the number of passes from 128 to 89 and 87, but throughput fell to 144.1 and 147.8 tok/s. The extra rows made the remaining passes longer and cooling added 1.55 and 1.22 seconds. The tests used other task markers after the main suite. The table above keeps the original eight-client comparison on identical prompts.

Peak GPU hotspot was 86 °C, VRAM reached 76 °C and the CPU reached 69.5 °C. The external monitor recorded no increase in swap usage.

### Timing the handoff between streams

The same [404-token continuation](#timing-the-same-404-token-continuation) ran with eight combinations of HIP event flags. The CPU always waited for coherent route data. The flags controlled how the host waited and whether GPU-only transfers between streams needed a system fence. See AMD's [HIP event API](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.1/reference/hip_runtime_api/modules/event_management.html) and [memory coherence guide](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.1/how-to/hip_runtime_api/memory_management/coherence_control.html). All 11 timed rounds matched the original 34,386 compact score fields. Mean active target times ranged from 14.80 to 14.95 ms per pass, with the original at 14.89 ms. Moeon retained the original flags.

### Integer activations on the CPU

An experimental kernel scaled each 32-value expert input block to 8- or 16-bit integers and applied AVX2 integer multiply-adds to the unpacked MXFP4 levels. The original FP32 inputs stayed available for the other projections. A single core processing synthetic 64-row groups took 247 µs per 4,096 outputs. The fastest integer implementations took 219 µs at 8 bits and 225 µs at 16 bits. Relative L2 errors were about 0.0043 and 0.000017 respectively.

The same change on the eight-core replay moved the active target time from 14.91 ms to 14.86–14.95 ms per pass. The four 8-bit variants changed two to four of the 521 best text tokens and shifted individual scores by up to 0.94. Both 16-bit variants kept all 521 winners with maximum score changes of 0.0041 and 0.0585. The CPU kernels still use float inputs.

### Drafting tool arguments across coding sessions

Set `MOEON_TOOL_DRAFT=1` for greedy tool turns with automatic draft depth and lookup enabled. The [RX 7900 XTX launch script](../examples/xtx-avx2.sh) enables it. Set the variable to `0` to compare against the original behavior. The API still returns a proposed tool call to the client for validation and execution.

A single unambiguous tool name can lead straight into a guess for the first required field. When the conversation contains an earlier call, moeon considers up to 12 of its argument tokens. It prefers the same function and otherwise looks for a call starting with the same field. Only the last 16,384 tokens of this conversation are searched. A mismatch ends that proposed continuation. Neither the prompt nor the permitted function names change. The original model scores every proposed token.

One agent can verify seven guesses alongside the pending input. With two to four active agents, the scheduler shortens each tool draft to keep a group of similar requests inside the eight-row path. Wider verification batches need the same workspace that holds [additional resident experts](#which-parts-of-a-decode-step-still-cost-time). At five or more active agents, the scheduler keeps the original behavior.

An instrumented build ran the six-turn [editing workflow](../tools/workflow.py) on one RX 7900 XTX and a Ryzen 7 5700X. The table shows median wall time including cooling, with a different task marker for each run. Each 32-line configuration ran at least twice. The longer case used three runs per setting.

| Concurrent agents | File lines | Original | Tool draft | Original passes | Tool draft passes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 32 | 2.41 s | 2.24 s | 61 | 59 |
| 4 | 32 | 3.54 s | 3.22 s | 92–93 | 95 |
| 2 | 256 | 3.60 s | 3.42 s | 74 | 66 |

With two agents and 32 lines, wide verification dropped temporary expert slots six times per workflow, releasing a median of 309 occupied entries. Keeping verification within eight rows eliminated those releases. Tool results still need the workspace during prefill. The four-agent run improved even though it made more passes. The shorter passes did less work each.

A single agent took a median of 1.18 s in the two runs with the new policy, compared with 1.25–1.47 s over three baseline runs. Cache warming matters here. With eight agents, a strict eight-row cap would leave no room to propose tokens when all eight are ready. It took more passes and varied from 5.05 to 5.92 seconds. The change applies to at most four active sessions. All 870 turns across the 32-line and 256-line experiments returned the expected calls, arguments and final answers.

### Checking the tool scheduler with real clients

[The validation run](results/tool-draft.json) on [5bac07f](https://github.com/tuukka-miettinen/moeon/commit/5bac07f) used the [same machine and settings](#one-launch-for-the-rx-7900-xtx-and-a-ryzen-with-avx2) with tool drafting enabled. The public workflow client interleaved two, one and four new sessions three times. All 126 turns passed.

| Agents | First run | Second | Third | Median | Prompt tokens reused |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.38 s | 1.35 s | 1.40 s | 1.38 s | 82.4% |
| 2 | 2.58 s | 2.26 s | 2.25 s | 2.26 s | 82.3% |
| 4 | 3.13 s | 3.11 s | 3.10 s | 3.11 s | 82.3% |

Real client checks used one tool each. Pi read a file and returned its verification phrase. Hermes Agent called the test function with the correct ticket and included its result in the next reply. Each ran separately with a clean client configuration. The timed workflows in the table used simulated tools and include loopback HTTP and cooling during inference. Between invocations, the CPU cooled to 54 °C or lower.

Solo timings varied between launches, so the gains with two and four clients appear more reliable. To repeat, start a local server with the tuned launcher. Keep the model paths, local profile and temperature settings the same in both runs. Set `MOEON_TOOL_DRAFT=0` on a separate launch for the comparison.

```sh
marker=619010
for clients in 2 1 4 2 1 4 2 1 4
do
  python3 tools/workflow.py --clients "$clients" --rows 32 --marker "$marker"
  marker=$((marker+1))
done
python3 tools/edits.py --rounds 2 --pause 6
```

All twelve full-file drafts matched the expected contents byte for byte. Across six requests per setting with the Q8_0 draft head enabled, source lookup reduced target passes from 330 to 198 for 1,218 output tokens. Generation rose from 197.2 to 289.3 tokens/s, including cooling during decode. The edits repeat substantial parts of the input. This measures a different workload from generating a fresh response after a long prompt.

Across this launch, including the sampling tests below, the GPU hotspot reached 85 °C, the CPU reached 67.9 °C and the monitor saw no increase in swap usage.

### When sampling changes the value of speculation

On the same server, the test varied `moeon_mtp_depth` with `moeon_lookup=false` and `reasoning_effort="none"`. Each cell combines the review and Rust prompts from [the draft benchmark](../tools/draft.py), with one warmed request per prompt. Rates count generated tokens after the first and include cooling during generation. These are short exploratory tests.

| Temperature | Seed | Output cap | Off | One guess | Two guesses | Three guesses |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.6 | omitted | 64 | 94.9 | 125.2 | 135.3 | 125.8 |
| 1.0 | omitted | 64 | 85.6 | 110.8 | 116.1 | 95.9 |
| 1.3 | omitted | 64 | 68.3 | 63.3 | 58.2 | 49.3 |
| 0.6 | 1 | 48 | 94.0 | 125.6 | 121.9 | 104.9 |
| 1.0 | 1 | 48 | 81.7 | 102.7 | 100.1 | 73.8 |
| 1.3 | 1 | 48 | 63.6 | 66.5 | 60.3 | 51.9 |

All 18 explicitly seeded messages with guesses matched their corresponding direct draws. Supplying the seed keeps the experts on GPU to reduce rounding differences. With the seed omitted, the request still starts from the same default random state, but it can use CPU experts. At 1.3, five of six such messages differed from direct generation. Only 14 of 218 guesses were accepted at depth two. At 0.6 and 1.0 all twelve messages matched, and depth two saved time. The two groups have different token caps, so compare across each row. This small sample does not establish a universal cutoff.

### Reducing the cost of the draft vocabulary

The test compared eight ways to make the Q8_0 head propose four tokens for [the same five continuations](#shorter-draft-searches). Each of the 1,295 positions got the same target state, and the order rotated at every step. Timing includes the prediction layer and reading the guesses. It excludes preparing a list of unusual tokens and any measured thermal pauses. The matches count how often the first one, two or four guesses agreed with the recorded continuation.

| Draft search | Median ms per guess | First | First two | All four |
| --- | ---: | ---: | ---: | ---: |
| 65,536 Q8 rows | 0.578 | 973 | 707 | 333 |
| 65,536 Q8 rows with history | 0.584 | 1,000 | 749 | 372 |
| 49,152 Q8 rows with history | 0.520 | 988 | 735 | 368 |
| 32,768 Q8 rows | 0.466 | 906 | 622 | 291 |
| 32,768 Q8 rows with history | 0.467 | 970 | 712 | 356 |
| 16,384 Q8 rows with history | 0.400 | 932 | 669 | 328 |
| 65,536 four-bit rows, six stripes unrolled | 0.472 | 973 | 707 | 332 |
| 65,536 four-bit rows, two stripes unrolled | 0.472 | 973 | 707 | 332 |

The history variant replaces the last 1,024 entries of the short list with distinct high IDs from the current conversation, filling any gaps with the usual tokens. A few recycled names made a difference. On the Rust task, ten of the 21 response tokens above the usual cutoff had already occurred. On the review task, seven of 30 had.

Another trial extended the neural draft with another match from the prompt. For the ordinary 65,536-row head, 11 of 18 such extensions matched at least once. Only 21 of 48 added positions agreed. The change saved six passes out of 552 in a replay, with extra work in those passes. Moeon kept the existing priority for source lookup.

In the four-bit experiment, a separate draft matrix uses the same scales and rounds signed Q8 codes to multiples of 18. The maximum temporary cost is 108 MiB at 65,536 rows. The target still scores every position with its original weights and all 262,144 tokens. A correct guess can save a pass. These timings alone cannot establish the speed of a full response.

### Checking the shorter draft on new tasks

A separate server test used the same target checkpoint, a warm prompt cache and two rounds per setting. The first four tasks were the [Rust, Python, review and JSON prompts](../tools/draft.py), with 224 output tokens per response and source lookup disabled. Their second round reverses the order within each prompt to reduce the effect of a cold expert cache. The 4K case used the same record summarization prompt as the first historical 4K request. The last column used four other [coding tasks](../tools/replay.py) covering iterators, an LRU cache, a shell function and a UTF-8 byte limit. The client warmed those tasks with a full generation and then requested 176 tokens. Source lookup was available on the record and additional coding tasks.

| Draft search | Initial four, both rounds | Initial four, second round | Cached 4K | Other coding tasks |
| --- | ---: | ---: | ---: | ---: |
| 65,536 Q8 rows | 158.5 | 161.0 | 129.3 | 153.8 |
| 65,536 Q8 rows with history | 162.4 | 164.1 | 128.7 | — |
| 65,536 four-bit rows | 162.4 | 166.3 | 130.6 | — |
| 65,536 four-bit rows with history | 164.7 | 166.6 | 130.3 | 154.5 |
| 32,768 four-bit rows with history | 166.5 | 166.9 | 125.7 | 153.6 |

Each cell is total tokens after the first divided by total generation seconds, including cooling. All 74 timed messages matched the corresponding baseline, including each 438-token reply on the 4K task. Those 4K replies differ from the historical 404-token response. Comparing the trials on the same process, the largest draft changes helped repetitive output more than the other coding tasks. Keeping the original draft head left an additional 108 MiB available for other uses. Peak GPU hotspot was 84 °C, the CPU reached 67.25 °C and swap usage did not increase.

### Overlapping the CPU thread pool with GPU submission

In [the 404-token replay](#timing-the-same-404-token-continuation), the CPU pool started at different points between the routing fence and the last GPU launch for the shared feed-forward network. The original code queues both resident and cold GPU jobs before the CPU calculation. Starting the CPU earlier also means reaching the synchronization point before the GPU has had as much time to finish the previous layer.

The two original runs averaged 14.85 ms per target pass. Six placements with a concurrent CPU task took 14.75–15.13 ms. Moving just the transfer submission took 14.93–15.29 ms. Moeon retained the original schedule. All eleven timed replays agreed on all 34,386 score fields. The GPU hotspot reached 81 °C and the CPU reached 68.9 °C.

### Fitting the 16K prompt into one batch

The benchmark rendered the historical 16,360-token prompt and ran it with a 16,384-token workspace, 130 permanent experts per routed layer and stage tracing. Each row is the average of two timed runs in opposite order. Each run started from the same restored expert cache. Cooling used a soft target of 82 °C on short calls and 79 °C on long ones. The first column includes measured cooling pauses. These are isolated prefill calls with all scores downloaded, excluding tokenization and HTTP.

| Tokens per chunk | Wall time | Excluding pauses | Expert pairs copied | CPU assignments |
| --- | ---: | ---: | ---: | ---: |
| 4,096 | 6.27 s | 4.59 s | 16,857 | 41,265 |
| 8,192 | 5.60 s | 4.10 s | 16,334 | 0 |
| 8,192 with CPU work | 5.60 s | 4.24 s | 10,454 | 21,038 |
| 12,288 with CPU work | 5.67 s | 4.29 s | 10,122 | 20,885 |
| 16,360 | 5.23 s | 4.01 s | 8,853 | 0 |
| 16,360 with CPU work | 5.28 s | 4.13 s | 6,150 | 10,457 |

A second single-batch control measured 5.29 s including pauses. Dividing the transfers into additional waves with CPU work took 5.31 s. Every repeated configuration reproduced its own scores exactly, and all 16 timed runs chose the same first token. The largest absolute difference across configurations was 1.08 in a final score. Different group sizes can change how a dot product is accumulated. Peak hotspot was 86 °C, the CPU reached 66.75 °C and swap usage stayed flat.

### Explicit global addresses and a two-row expert kernel

A test build told the HIP compiler which pointers refer to global memory. It also assigned two rows of the expert up projection to each wave and let separate lanes apply the clamped activation. On a synthetic group of 22 jobs, the faster up projection took 49.6 µs against 62.3 µs for the original. The next test rotated the individual changes and their combinations over 13 replays of the same 193 verification groups. All 34,386 score fields matched on every replay.

The two control replays averaged 16.40 ms per step, including the neural draft and excluding cooling. Applying the alternate kernels throughout averaged 16.42 ms. Changing just the two expert projections took 16.39 ms. On the [16,360-token prompt](#fitting-the-16k-prompt-into-one-batch), switching all the kernels at once reduced active prefill time from 3.97 to 3.89 s. The two 4K controls averaged 1.28 s including pauses, against 1.30 s with the changes. Both prefill tests reproduced all output scores. Moeon kept the original kernels.

### Selecting ten experts in one wave

For a target batch of at most eight rows, each 32-lane wave selects the ten experts for a token. Each lane holds sixteen consecutive router scores. On ties, the lowest winning lane and then the lowest matching column give the smallest expert ID. The bias affects selection alone. The kernel normalizes the original sigmoid values in their original order.

The routing test checked twelve routed blocks at every batch size from one to eight and 192 additional synthetic rows including exact ties. The faster candidate reduced the median for the combined router, latent projection and host copy at three rows from 36.7 to 33.0 µs. Run `cargo run --release --example short_routing` with `MOEON_MODEL` set to compare routing kernels, including ties.

The timing test then rotated the two methods through the [404-token continuation](#timing-the-same-404-token-continuation) eight times. Each method handled the same 193 groups four times. Average target time went from 14.91 to 14.78 ms and time including the neural draft from 16.40 to 16.31 ms, excluding cooling. All 34,386 score fields matched on every pass through the continuation. Peak hotspot was 80 °C and the CPU reached 68.4 °C. These measurements isolate routing. They do not predict the duration of a complete tool call.
