# Performance on AM4

Moeon v0.1.0 was tested on a Ryzen 7 5700X, 96 GiB DDR4-3200 and a 24 GiB RX 7900 XTX capped at 283 W. All rates below include any time spent cooling. Model loading is excluded.

| Question | Measurement |
|---|---|
| How fast is the standard AM4 setup with and without a draft head? | [128-token HTTP replay](#http-replay-with-the-new-thermal-defaults) |
| How do other engines handle identical requests? | [Cross-engine test with up to 512 output tokens](#engine-comparison-on-am4) |
| What do automatic cooling pauses cost? | [Same prompts with pauses on and off](#effect-of-cooling-pauses) |
| How long does a coding agent wait? | [Tool calls and visible answers](agents.md#client-and-workflow-checks) |
| What if a million-token conversation is already cached? | [Retrieval, edits and branches](#full-window-retrieval-and-edits) |
| What happens when several long chats resume together? | [Mixed long-context edits](#mixed-long-context-edits) |
| How can a change be measured locally? | [AM4 settings](#am4-profile) and [repeatable HTTP measurements](#repeatable-http-measurements) |

A **cold prompt** reused zero cached tokens. A server can be warm while processing a cold prompt. First token includes reasoning. First text measures when the client received the first visible part of the answer.

## HTTP replay with the new thermal defaults

Moeon `d3e2cc0` ran the [AM4 launcher](#am4-profile) with [automatic thermal management](setup.md#thermal-management). Each row used a fresh server and the default Moeon profile. The last row summarizes the second half of a separate six-round run. The two draft rows used the Q8_0 head and a local expert histogram.

**Median prefill / decode tok/s** for 4,096 and 16,360 uncached inputs with 128 generated tokens.

| Settings | Rounds | 4K prefill / decode | 16K prefill / decode |
|---|---:|---:|---:|
| Text only | 1–3 | 5,347 / 123.2 | 5,196 / 131.0 |
| Draft and profile | 1–3 | 5,201 / 168.2 | 5,130 / 173.2 |
| Draft and profile | 4–6 | 5,199 / 167.6 | 5,087 / 171.3 |

The [three replays](results/am4-v010-thermal.json) matched all 24 uncached request and reply hashes and four follow-ups from `07cb3e8`. The 16K repeat restored all 16,360 positions and took 20 ms to the first reasoning token. Cooling totaled 204 ms across the 12 requests in the six-round run, all during prefill. The 128-token generations spent the entire allowance on reasoning.

These requests cleared the [5,000 prefill and 160 decode targets](handoff.md#starting-point-for-v011) with drafting. The longer [engine comparison](#engine-comparison-on-am4) uses different prompts, answers and draft acceptance rates. Compare timings within each test.

### Reproduce the 128-token replay

Start with [setup](setup.md#start-the-server). Leave `MOEON_MTP` and `MOEON_EXPERT_PROFILE` unset for text only. To reproduce the draft rows, load the [Q8_0 head](setup.md#optional-multi-token-prediction) and [an expert profile](#build-a-local-expert-profile). The exact histogram depends on the local workload. Use a fresh server for each command.

```sh
python3 tools/replay.py --cases 4k 16k --tokens 128 --rounds 3 --run 31014323 --clients 2 --pause 1 --require-cold
python3 tools/replay.py --cases 4k 16k --tokens 128 --rounds 6 --run 31014326 --clients 2 --pause 1 --require-cold
```

For six rounds, select rounds 4–6 for each input length in `measurements`. The client’s top-level `medians` cover every round.

## v0.1.0 source preview

The [paired trials](results/am4-v010-http.json) compared the previous default at `7c9140d` with the [scaled Q8 correction](precision.md#scaled-q8-in-the-default-profile) at `07cb3e8`. Both used earlier pacing settings. The order reversed between the three- and six-round trials. Scaled Q8 reduced median active prefill throughput by **1.45–1.87%**. It changed 17 of 18 generated reasoning streams. The one-token kernels stayed the same, but prompt state changed.

A [fresh source build](results/am4-v010-release.json) reproduced all six uncached request and response hashes and four follow-ups from the corrected profile. Moeon (increased precision) had about 30–32% lower active prefill throughput on this replay. Both profiles passed the two-client coding workflow.

## Engine comparison on AM4

The [30 December replay](results/am4-v010-unpaced.json) ran Moeon v0.1.0 at `538b625`, [Pyroclast 0.6.3](results/am4-pyroclast-063.json) at `4342abb` and [llama.cpp b13762 on Vulkan](#llamacpp-on-vulkan). Moeon ran with the [thermal defaults](setup.md#thermal-management) from `d3e2cc0`. The increased-precision control used a lower GPU pacing target after two interrupted runs. The case was open for every row. Each server used eight slots, a 65,536-token context, the same [MXFP4_MOE shards](nemochonk.sha256) and the [Q8_0 draft head](setup.md#optional-multi-token-prediction).

**Median tok/s across three rounds.** The [README](../README.md#speed-on-am4) gives the best rate in each column for the standard servers. The fastest prefill and decode can come from different rounds. The two rows marked “pauses off” used a [test build](#effect-of-cooling-pauses).

| Engine | 4K prefill | 4K decode | 16K prefill | 16K decode | 8 clients total |
|---|---:|---:|---:|---:|---:|
| Moeon | 5,132 | 154.3 | 5,125 | 155.4 | 298.1 |
| Moeon, pauses off | 5,117 | 155.1 | 5,129 | 155.3 | 301.9 |
| Moeon (increased precision) | 2,898 | 153.0 | 2,716 | 153.7 | 298.9 |
| Moeon (increased precision), pauses off | 3,605 | 153.8 | 3,606 | 154.0 | 302.7 |
| Pyroclast 0.6.3 | 4,202 | 127.2 | 4,521 | 125.2 | 174.0 |
| llama.cpp Vulkan | 996 | 43.8 | 1,021 | 42.9 | 50.6 |

Moeon and Pyroclast used a 16,384-token batch limit and the same local expert histogram. Moeon started with 4,872 resident expert slots and a 512 MiB prefix cache. Pyroclast loaded 4,891 slots. No external wrapper paused any engine. An independent supervisor could stop a run for temperature or memory pressure.

### What the client measured

Each configuration started with a fresh server on loopback. The [benchmark clients at `a1c0bbe`](https://github.com/tuukka-miettinen/Pyroclast/tree/a1c0bbef2b1121d3a86ad467b807b3ed2e621c66/tools) used marker `34b2ea43` for code and concurrent requests and nonce `a68c1225` for chat. The requests had the same hashes as the [earlier comparison](results/am4-v010-engines.json). Each server ran the following sequence with four seconds between cases.

1. Warm up on code, then time three requests for one token after 1,058 fresh input tokens (1,068 on llama.cpp). Discard the readiness check.
2. Run three rounds of a 44-token question, a 4,096-token prompt and a 16,360-token prompt. Change the marker each round. The latter prompts have 289 and 1,165 synthetic records. Use greedy generation, low reasoning effort and a 512-token cap. Every timed prompt had zero cached tokens.
3. Check four instructions, four retrieval tasks and four tool calls requesting no reasoning. Both Moeon profiles and Pyroclast passed all 12. The llama.cpp template handled this request differently, as described below.
4. Send three bursts of eight simultaneous requests. Each burst generated 1,024 tokens. Divide that total by elapsed time from the first request to the last finish, including prefill.

### Latency and API checks

These are medians for the standard servers. Time to first token includes reasoning. A dash means the server did not separate reasoning from the visible answer. The 12 checks cover the API and output format. For numerical accuracy, see the [fixed-history comparison](precision.md#engine-comparison-on-am4).

| Engine | Code prefill, tok/s | Short decode, tok/s | 4K first token / text (s) | 16K first token / text (s) | API checks |
|---|---:|---:|---:|---:|---:|
| Moeon | 1,961 | 155.2 | 0.82 / 2.46 | 3.23 / 5.27 | 12/12 |
| Moeon (increased precision) | 1,835 | 154.8 | 1.44 / 2.92 | 6.05 / 8.63 | 12/12 |
| Pyroclast 0.6.3 | 2,170 | 153.5 | 1.01 / 2.68 | 3.66 / 7.17 | 12/12 |
| llama.cpp Vulkan | 641 | 45.7 | 4.21 / — | 16.13 / — | 0/12 |

Pyroclast’s nine short, 4K and 16K replies differed from its earlier run. The server also reported different CPU cost estimates at startup. System swap usage grew by 41 MiB, with more than 24 GiB of RAM still available. Different output lengths and accepted draft counts limit how much a change in decode speed can tell you about cooling.

Against the earlier comparison, 11 of 24 concurrent replies changed for Pyroclast and 22 of 24 for llama.cpp. All 26 single requests on llama.cpp matched. The output check covers streamed text and reasoning, generated length and finish reason. Tool calls are scored separately.

### Effect of cooling pauses

The standard Moeon server used [automatic temperature management](setup.md#thermal-management). A separate build skipped the wait when a reading reached the cooling threshold. It kept the temperature checks, GPU queue limit, emergency stops and external supervisor. The fan settings and power cap stayed fixed. The release has no switch for this experiment.

With the case open, turning off pauses changed Moeon’s median prefill by −0.29% at 4K and +0.08% at 16K. Decode changed by +0.48% and −0.07%. Eight-client throughput rose by 1.29%. All 50 reply checks matched. The standard server spent just 9 ms cooling across the six long prefills and none during their decode. The rest of its 350 ms of cooling came from the API checks (301 ms) and concurrent bursts (39 ms).

With increased precision, the run with automatic pacing started warmer and used a lower cooling threshold. It spent 4.71 s cooling across the six long prefills and none during their decode. The run without pauses was 24.4% faster at 4K prefill and 32.8% faster at 16K. This comparison cannot isolate the cost of the default settings. All 50 reply checks matched between the two runs. Three of the 24 concurrent replies in each run differed from the earlier comparison.

Each pair used identical requests on fresh servers. The runs without pauses started cooler. Three rounds per server are too few to attribute a small difference to pacing. Both profiles passed all 12 API checks with pauses on and off. In a separate [fixed-history check](precision.md#quick-check-for-performance-changes), both test profiles reproduced their respective fixtures bit for bit across 12,845,056 FP32 logits, three greedy choices and 30 draft proposals.

The first pair, before the case was opened, also changed median prefill and decode by less than 1% at both prompt lengths. All 50 reply checks matched. The supervisor stopped one increased-precision attempt during its first 16K prefill. After the case was opened, it stopped one default-profile attempt when a retrieval request heated the GPU before its fans restarted. Those two attempts had cooling pauses disabled. It also stopped two increased-precision runs with automatic pacing at the default target, during the third and fourth retrieval checks. The [report](results/am4-v010-unpaced.json) records the first pair and the incomplete attempts separately. The tables use only complete runs with the case open.

### llama.cpp on Vulkan

The [settings and hashes](results/am4-v010-unpaced.json) identify the b13762 executable and libraries. The server used Flash Attention, a unified KV cache and `draft-mtp` with eight threads for prefill and decode. Prompt reuse was disabled. The run accepted 707 of 1,701 guesses at 4K and 824 of 1,933 at 16K across three rounds.

The cache size selected by `--moe-cache-fit` alone exceeded the Vulkan buffer limit. The benchmark set `--moe-cache-mib 8064 --n-cpu-moe 36 --load-mode none`, leaving the last two routed layers on the GPU. Of three preliminary CPU shares for misses (0%, 62% and 100%), 0% was fastest on code prefill and short decode. All three full rounds used that setting.

The 4K and 16K token counts matched. On the code request the GGUF chat template produced 1,068 input tokens and the single generated token yielded no visible text. On longer requests it returned reasoning in the content field, so the first answer time is unavailable. The table shows the first streamed content event for this build.

The GGUF template maps `reasoning_effort: none` to low reasoning and has no field for tool definitions. With this template, 0 of the 12 raw API checks passed. The first eight replies missed the exact text or JSON format and the last four produced no structured tool call. A different template or response parser could change this result.

## AM4 profile

After [building and verifying the model](setup.md#build-and-verify), run the [AM4 launcher](../examples/am4-xtx.sh) from the source directory. Use [the settings table](setup.md#start-the-server) to compare it with `moeon serve`.

```sh
sh examples/am4-xtx.sh --port 8080
```

At `MOEON_HOT=174` and `MOEON_BATCH=16384` the draft runs left little spare VRAM before serving. If other applications use the card, `MOEON_HOT=160 sh examples/am4-xtx.sh` leaves about 1.2 GiB more. Changing expert placement can [change scores](precision.md#batch-size-and-expert-placement).

The [AM4 worker setting](../crates/moeon-core/src/engine/host/am4.rs) counts distinct physical cores in the process affinity mask and respects the parallelism available to the process. It leaves placement to Linux. Without topology information it budgets two logical CPUs per core, rounding up. At most six workers handle small jobs. Large batches of sparse experts can use up to eight, with at least three groups per worker. Consecutive rows for one expert form groups of up to four. The caller counts as one worker, so a 5700X starts seven helpers and normally wakes five. Numeric settings keep a fixed pool of 1–16 workers. Zero turns CPU offload off.

The launcher also enables [faster cache adaptation and CPU work above 4K](optimizations.md#placement-and-cpu-work). The long-prompt row budget applies to one packed pass, even when each conversation is shorter.

## Build a local expert profile

Run a representative set of conversations, wait for the requests to finish and stop the server with Ctrl-C. Choose a new filename in an existing directory. On the next launch, set `MOEON_EXPERT_PROFILE` to that file.

```sh
sh examples/am4-xtx.sh --profile-out "$HOME/agents.eprof"
# After Ctrl-C
MOEON_EXPERT_PROFILE="$HOME/agents.eprof" sh examples/am4-xtx.sh
```

On clean shutdown after at least one target pass, the server writes a new file without overwriting an existing one. The profile stores a sample count and a 28 × 512 array of aggregate expert counts. It excludes text, token IDs and request order. Keep the profile private since it describes the workload.

Each evaluated target row adds ten counts to every routed layer. This includes fresh prompt rows and speculative inputs, even if a proposal is later rejected. Cached rows add nothing. A long document can dominate a short conversation, so include typical tool results and output lengths. Use separate prompts when checking whether the profile helps. The running cache continues adapting either way.

## Long conversations and images

### Full-window retrieval and edits

A million-token limit tells you what fits. To test a follow-up turn, [context.py](../tools/context.py) puts a six-digit code 5% of the way into a synthetic job log. It asks for the code, changes only the last instruction and asks for the same code prefixed with `PASS-`. Reasoning is off. Both answers have to match exactly and stop normally.

The [v0.1.0 test](results/am4-v010-release.json) used [these launcher and client settings](setup.md#retaining-a-million-token-conversation), a Q8_0 draft head and a local expert profile. The server allowed 8 GiB for live KV in RAM, kept at least the last 131,072 positions on the GPU and used a 16 GiB prefix retention budget. The AM4 default of 512 MiB cannot retain the whole log.

| One request per case | Prompt positions | Reused | Newly processed | Time to first visible text |
|---|---:|---:|---:|---:|
| Fresh log | 1,048,320 | 0 | 1,048,320 | 9 min 29 s |
| Edited question | 1,048,322 | 1,048,064 | 258 | 615 ms |

Both answers were correct. Cold prefill reached 1,843 tok/s. Cooling across the two requests totaled 192 seconds. RAM held 8,190 MiB of KV with 1,638 MiB of index data on the GPU. The server reduced GPU-resident expert slots from 4,872 to 2,880.

Four branches on this cached history returned the correct codes in 3.73 s total. The next test warmed a Rust prompt of 1,048,323 tokens and generated 128 tokens per draft setting with source lookup disabled. Reply and finish reason matched across all three settings. After the first token, throughput was 50.1 tok/s with drafting off, 73.1 at depth three and 84.9 at automatic depth. Automatic depth accepted 75 of 102 proposals. Each setting ran once.

The edit saved a long prefill because almost the whole prompt matched. Changing the system message or tool definitions near the beginning can lose that reuse. Retrieving one code in a repetitive log does not measure comprehension of a million tokens of source code.

### Mixed long-context edits

The [controlled comparison](results/am4-mixed-pacing.json) appended new tokens to branches of a synthetic Rust conversation. The branches shared 245,760 tokens. The earlier implementation at `538b625` scored mixed batches without the per-conversation filter. The new path [filters each eligible history independently](design.md#what-fits-where), shares key reads within each conversation and can gather selected KV rows from RAM.

| Tokens appended per conversation | Before | After | Speedup |
|---|---:|---:|---:|
| 9 and 19 | 103 ms | 81 ms | 1.27× |
| 32 and 17 | 169 ms | 144 ms | 1.17× |
| 128 and 129 | 474 ms | 238 ms | 1.99× |
| 257, 233, 128 and 173 | 1.22 s | 403 ms | 3.03× |
| 2,048 each in two chats | 5.88 s | 1.59 s | 3.70× |
| 4,096 each in two chats | 11.81 s | 2.93 s | 4.04× |

These are elapsed times for the packed append only. The prefix was already cached. HTTP, draft verification, text generation and restoring the test state are outside the timer. Each case warmed once and ran in the order before, after, after, before. The table shows the mean of two observations per path including cooling. The benchmark restored the same expert cache each time and checked traffic counters. It used the AM4 CPU/GPU split, 128 hot experts per routed layer, a 1 GiB RAM budget for KV, one recent block in VRAM and a lower cooling target. Adaptive pacing was off.

All 13 cases matched bit for bit across 28,835,840 FP32 scores and 123 draft IDs per sweep, including follow-ups and branches from within the new text. The 32- and 17-token edits avoided staging 880 MiB of KV pages by reading selected rows directly. Separate GPU-only checks passed 12 cases with RAM-backed KV and the same 12 with resident KV. Actual agent latency depends on how many conversations resume together and how much history is still cached.

### Image prompts and draft verification

The [image and KV checks](results/am4-v010-release.json) used the Q8_0 draft head and [BF16 projector](setup.md#image-input) for vision. The server identified two colors after a 32,768-token log and restored all 32,852 positions on each repeat. A two-image reply matched at draft depths zero and three, with 54 of 121 proposed tokens accepted. During a separate large image upload, the server ran 48 interleaved steps and the largest gap between text events was 173 ms.

The [resident versus RAM-backed comparison](../examples/spill.rs) at `1e531dd` included a new chat sharing a batch with a sparse edit. [All 4,456,448 FP32 scores and three proposals matched](results/am4-mixed-pacing.json), including rollback and restore. An earlier test [interrupted a 16,384-token append](../examples/interrupt.rs) after a 196,608-token history to run a short stream. All 63,438,848 scores and three proposals matched their uninterrupted references across 239 interruptions.

## Repeatable HTTP measurements

Use [`tools/replay.py`](../tools/replay.py) to compare two Moeon builds. It uses synthetic prompts with the same lengths as the engine comparison and different content. Use a fresh server, the same `--run` and identical launch settings for both builds. `--require-cold` rejects cache hits. Use `--repeat-input` instead for deliberate cache reuse.

```sh
mkdir -p results
python3 tools/replay.py --require-cold --rounds 3 --run 70639210 --pause 4 > results/before.json
# Restart the server with the candidate build here.
python3 tools/replay.py --require-cold --rounds 3 --run 70639210 --pause 4 > results/after.json
python3 tools/compare_replays.py results/before.json results/after.json
```

The [comparison](../tools/compare_replays.py) checks the initial model, precision profile, context and slot counts. It pairs each round by case and client. It rejects missing requests, cache hits, different token counts or finish reasons, and changes to any of three digests covering the request body, combined output and visible answer. A mismatch in concurrent runs can come from different scheduling. Investigate it with a fixed replay. Matching streamed text still leaves the [bitwise score and draft checks](optimizations.md#between-optimizations) to run.

For decode, read `tokens_per_pass` alongside `decode_pass_ms`. The first counts output tokens after the first token per target pass, including accepted guesses. The second divides elapsed decode time by the number of passes. It includes drafting, verification, scheduling and cooling. A one-token reply has no decode pass. The report keeps the full `speculation` counts for each request and the draft settings in `usage`. When those counters are missing from older reports, the comparison omits the corresponding rates.

To measure ten minutes of continuous demand, run the following command on a fresh server. Each burst starts eight requests together and waits for every stream to finish. The next burst starts without a deliberate pause.

```sh
python3 tools/replay.py --duration-s 600 --clients 8 --tokens 128 --run 70639210 --require-cold > sustained.json
```

`--duration-s` selects only the `clients` case. It stops submitting bursts at the deadline and lets the last one finish. The `sustained.combined_tps` field divides actual generated tokens by the full elapsed time, including prompt processing, cooling, synchronization and stats requests. The median of the individual bursts can differ from this rate.

| Case | Input tokens | Work |
| --- | ---: | --- |
| `short` | 44 | Explain a cache miss and write code |
| `code` | 1,058 | Process Rust declarations and begin a response |
| `4k` | 4,096 | Parse a job log, aggregate rows and write a test |
| `16k` | 16,360 | Repeat with a longer log |
| `clients` | Varies | Up to eight independent programming tasks released together |
| `1m` | 1,048,448 | Opt in with `--context 1048576` and leave 128 positions for output |

The code request asks for one token. The short and log tests use low reasoning effort. `first_ms` includes the queue, prompt processing and time to the first text or reasoning delta. `visible_ms` is null if the reply contains no visible text. Use `--mtp-depth 0 --no-lookup` to measure direct decoding on a server with the draft head loaded.

See [request timings](setup.md#reading-request-timings) to separate cached work, active rates and cooling. Concurrent requests can share a pause. Compare `thermal_pause_s` before and after the batch instead of summing per-request waits.

### CPU pacing with the standard GPU settings

The [AM4 launcher](../examples/am4-xtx.sh) enables `MOEON_CPU_PACING=1` and selects the CPU target in the [thermal settings guide](setup.md#thermal-management). This requires the Ryzen `k10temp` sensor. Direct server launches in standard mode monitor the GPU and only add CPU pacing when requested. Use `/stats` to verify the effective thresholds and see cumulative cooling time. Fan curves and power limits remain under system control.

### Quiet operation

Run `MOEON_QUIET=1 sh examples/am4-xtx.sh` to space work according to sensor readings and fan speed. Quiet mode uses lower pause thresholds for GPU junction, edge and memory (69, 57 and 72 °C) and pauses at 67 °C on the CPU until it falls below 66 °C. These thresholds apply in quiet mode even if you set a higher target. The [monitor](../crates/moeon-core/src/thermal.rs) also adds short rests before a threshold is reached. Include this time in comparisons.

## Earlier measurements

The [original performance notebook at `538b625`](https://github.com/tuukka-miettinen/moeon/blob/538b6256d1f5192a5bbe249af530f9d2b01407f6/docs/performance.md) and its [raw results](https://github.com/tuukka-miettinen/moeon/tree/538b6256d1f5192a5bbe249af530f9d2b01407f6/docs/results) preserve the earlier kernel trials, placement experiments and pre-release HTTP runs with their original settings. Use the [current tuning procedure](optimizations.md#between-optimizations) for a new comparison.
