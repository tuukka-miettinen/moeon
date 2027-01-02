# Performance on AM4

These measurements identify the tested revisions and workloads. The test system used a Ryzen 7 5700X, 96 GiB DDR4-3200 and a 24 GiB RX 7900 XTX capped at 283 W. Rates include time spent cooling unless marked active. Model loading is excluded.

| Question | Measurement |
|---|---|
| What changed in v0.4.1? | [NemoChonk latency and throughput](#nemochonk-in-v041) and [Qwen4 with UD-Q4_K_XL](qwen4.md#measured-performance) |
| How did v0.4.0 compare with v0.3.0? | [NemoChonk with the AM4 defaults](#nemochonk-in-v040) |
| What did the earlier cooling experiments measure? | [Coding and long prompts](#nemochonk-with-lower-temperature-targets) |
| Does adaptive drafting help when sampling with a seed? | [Seeded coding prompts](#adaptive-drafting-for-sampled-replies) |
| How fast is the standard AM4 setup with and without a draft head? | [128-token HTTP replay](#http-replay-with-the-new-thermal-defaults) |
| How quickly does a sampled chat start? | [BetterBench](#betterbench) |
| How do other engines handle identical requests? | [Cross-engine test with up to 512 output tokens](#engine-comparison-on-am4) |
| What do automatic cooling pauses cost? | [Same prompts with pauses on and off](#effect-of-cooling-pauses) |
| How long does a coding agent wait? | [Tool calls and visible answers](agents.md#client-and-workflow-checks) |
| What if a million-token conversation is already cached? | [Retrieval, edits and branches](#full-window-retrieval-and-edits) |
| What happens when several long chats resume together? | [Mixed long-context edits](#mixed-long-context-edits) |
| How can a change be measured locally? | [AM4 settings](#am4-profile) and [repeatable HTTP measurements](#repeatable-http-measurements) |

A **cold prompt** reused zero cached tokens. A server can be warm while processing a cold prompt. First token includes reasoning. First text measures when the client received the first visible part of the answer.

## NemoChonk in v0.4.1

Median time to first token fell **6.5% for new short chats** and **7.4% for follow-ups** in four scripted conversations with test output. The [updated engine](https://github.com/tuukka-miettinen/moeon/commit/d817c9a900820ec539da08eb0048756717094057) shares more of the work in short Q8 projections and can read sparse down columns once for two routes to the same expert. The [implementation notes](optimizations.md#placement-and-cpu-work) describe when it uses each path.

| Workload | Pairs | v0.4.0 median ms | v0.4.1 candidate median ms | Faster pairs |
|---|---:|---:|---:|---:|
| New short chats | 256 | 168.14 | 157.15 | 252 |
| First turn in a tool session | 16 | 437.03 | 414.71 | 16 |
| Follow-ups with a cached prefix | 176 | 196.81 | 182.19 | 176 |
| Exact repeats | 96 | 0.39 | 0.38 | 52 |
| Generated build logs | 32 | 324.44 | 324.27 | 21 |
| Coding prompts | 12 | 306.24 | 296.02 | 11 |
| At least 320 new tokens | 24 | 422.70 | 423.29 | 12 |
| All requests | 588 | 166.50 | 155.88 | 528 |

The [paired measurements](results/am4-v041-ttft.json) timed each local HTTP request from the POST to the first streamed reasoning, answer or tool content. We ran v0.4.0 first, the candidate twice and v0.4.0 again, starting a fresh server each time. Each handled two warmups and 294 timed requests with vision, an 8 GiB prompt cache and a 524,288-token context. The candidate used the same engine source as v0.4.1 before the package version changed.

The 588 pairs covered 246 distinct requests, including exact repeats, generated logs and code. The longer-input row overlaps other groups. Short chats used a four-token cap. The scripted follow-ups used fixed seeds and a ten-token cap. Reply hashes, prompt lengths, cached token counts and CPU expert job counts matched for every pair. The [sampled BetterBench run](#betterbench) uses different requests and output limits.

### Throughput at the AM4 defaults

The [v0.4.1 release build](results/am4-v041-defaults.json) and [v0.4.0](results/am4-v040-defaults.json) used the same NemoChonk Uncensored weights, Q8_0 draft head, local expert profile and requests. Both used the 86 °C prefill and 90 °C decode hotspot targets. Rates include cooling pauses.

Median tok/s across three rounds with 4,096 and 16,360 uncached input tokens. The coding replay allowed 128 output tokens and record summaries allowed 512. The eight-client column includes prefill and 128 generated tokens per client.

| Version and task | 4K prefill | 4K decode | 16K prefill | 16K decode | 8 clients total |
|---|---:|---:|---:|---:|---:|
| v0.4.0 · coding replay | 5,304 | 180.1 | 5,299 | 183.0 | — |
| v0.4.1 · coding replay | 5,319 | 180.6 | 5,302 | 183.2 | — |
| v0.4.0 · record summaries | 5,202 | 166.5 | 5,300 | 161.1 | 318.3 |
| v0.4.1 · record summaries | 5,259 | 166.2 | 5,270 | 160.3 | 319.0 |

Across the three record summaries, 4K prefill was 5,090–5,275 tok/s and 4K decode was 161.7–168.7 tok/s. At 16K the ranges were 5,252–5,320 and 159.3–160.7 tok/s respectively.

All 50 comparison replies and all six coding replays matched v0.4.0. NemoChonk passed 12 of 12 instruction, retrieval and tool checks. The coding replays used the whole output budget for reasoning. With record summaries, first visible text arrived after a median of 2.19 s at 4K and 5.18 s at 16K. Three rounds give limited evidence for small differences in throughput.

## NemoChonk in v0.4.0

The [v0.4.0 run](results/am4-v040-defaults.json) and [v0.3.0 run](results/am4-v030-defaults.json) used the same Uncensored weights, Q8_0 draft head, local expert profile and request bodies. The GPU hotspot targets were 86 °C for large prefills and 90 °C for decode. Cooling pauses count toward the times below.

Median tok/s across three rounds on each workload. The input lengths were 4,096 and 16,360 uncached tokens. The coding replay allowed 128 output tokens and record summaries allowed 512. The eight-client bursts used 128 output tokens per request and include prefill time.

| Version and task | 4K prefill | 4K decode | 16K prefill | 16K decode | 8 clients total |
|---|---:|---:|---:|---:|---:|
| v0.3.0 · coding replay | 5,267 | 176.5 | 5,259 | 179.7 | — |
| v0.4.0 · coding replay | 5,304 | 180.1 | 5,299 | 183.0 | — |
| v0.3.0 · record summaries | 5,226 | 162.4 | 5,271 | 157.0 | 315.8 |
| v0.4.0 · record summaries | 5,202 | 166.5 | 5,300 | 161.1 | 318.3 |

Across the three v0.4.0 record summaries at each length, 4K prefill ranged from 5,136 to 5,209 tok/s and 16K decode ranged from 159.9 to 161.1 tok/s. The 4K prompts included 8.9 to 17.0 ms of cooling time.

The [benchmarked code](https://github.com/tuukka-miettinen/moeon/commit/d56b7c6b1e8b25579594e4bdc6a05ec579081426) produced the same 50 replies as v0.3.0 in the comparison and passed all 12 instruction, retrieval and tool checks. Both runs of the shorter coding replay spent the entire output budget on reasoning. For the longer record summaries, median time to first token was 0.81 s at 4K and 3.11 s at 16K. Visible text took 2.20 s and 5.14 s respectively.

A separate [Pi and tool-use comparison](agents.md#nemochonk-tool-use-on-am4) measures elapsed time for file edits, screenshots and follow-ups. Those tasks can benefit from reusing a prompt or predicting longer parts of a tool call. Results depend on the conversation and the text the model generates.

## NemoChonk in v0.3.0

The [v0.3.0 rerun](results/am4-v030-defaults.json) and the [previous README benchmark](results/am4-39e6861-http.json) used the same requests, weights and [AM4 settings](#am4-profile). With the fans running, the service and benchmarks start cooling at **86 °C for large prefills and 90 °C for decode**. The GPU memory threshold is 83 °C and the CPU threshold is 85 °C.

Each test started a fresh text-only server with fast prefill, a local expert profile, the Q8_0 draft head, 4,872 expert slots, eight client slots, a 65,536-token context and 512 MiB of prefix cache. Each timed single-client prompt was uncached.

**Median tok/s across three rounds**, including cooling pauses.

| Build and task | 4K prefill | 4K decode | 16K prefill | 16K decode | 8 clients total |
|---|---:|---:|---:|---:|---:|
| `39e6861` · coding replay | 5,200 | 170.0 | 5,103 | 173.0 | — |
| v0.3.0 · coding replay | 5,267 | 176.5 | 5,259 | 179.7 | — |
| `39e6861` · record summaries | 5,075 | 153.4 | 5,109 | 151.0 | 301.2 |
| v0.3.0 · record summaries | 5,226 | 162.4 | 5,271 | 157.0 | 315.8 |

The [coding replay](#reproduce-the-128-token-replay) allows 128 output tokens. The [record summaries](#what-the-client-measured) allow 512. The eight-client bursts use 128 tokens per request. Moeon v0.3.0 passed 12 of 12 instruction, retrieval and tool checks. With three rounds and some differences in generated text, small changes can reflect variation between requests.

### Time spent cooling

The [first v0.3.0 measurements](results/am4-v030-http.json) used a service override that triggered cooling at 77 °C for large prefills and 80 °C for decode. The rerun used the same executable and prompts with the override removed. For 16K record summaries, the median cooling pause fell from 1,114 ms to zero during prefill and from 711 ms to zero during decode. The GPU also started the full comparison cooler (47 °C compared with 58 °C), so the change in thresholds alone may not explain the entire difference. The independent monitor recorded a peak hotspot of 84 °C across the two reruns. The server sampled a peak of 83 °C.

At 16K, median prefill rose from 3,716 to 5,271 tok/s and median decode rose from 125.2 to 157.0 tok/s. All 50 responses in the full comparison and all six coding replies matched across the two v0.3.0 settings in content, length and finish reason. The [README](../README.md#speed-on-am4) uses elapsed rates. The JSON files also report active rates with the measured cooling pauses subtracted.

### Earlier comparison with `f162ed9`

The [original release comparison](results/am4-v030-http.json) tested [`f162ed9`](https://github.com/tuukka-miettinen/moeon/commit/f162ed90641b5992525d3f178a187d75fe68ad6c) and v0.3.0 under the same earlier 77/80 °C settings. The following placement and transfer measurements come from that comparison.

[Compact expert storage and grouped GPU uploads](optimizations.md#placement-and-cpu-work) leave more memory for the active workload. Changing which experts fit on the GPU can change the order of floating-point operations. For a numerical check, replay the same token IDs with expert placement fixed. The fast and accurate prefill and decode captures each matched all 384 × 262,144 FP32 scores against the previous build.

The two builds started with the same expert budget. At the end of the coding replay, v0.3.0 still had 4,823 permanent slots in VRAM, compared with 4,640 on the earlier build. All six responses reached the 128-token cap during reasoning. To check whether placement explained the differences, we repeated the six prompts with `--hot 150`. Both versions kept all 4,200 permanent slots and reported the same routing and draft counts. All six reply hashes matched. Expert weight copies fell from 122.71 GiB to 120.27 GiB.

During the 50-request comparison, v0.3.0 copied 169,982 compact up projections. At 64 KiB saved per copy, that reduced the amount sent by 10.37 GiB for those same transfers. The server recorded 494.46 GiB of explicit expert weight copies in total. This counter excludes direct GPU reads from mapped RAM and CPU reads.

## NemoChonk with lower temperature targets

The [31 December measurements](results/am4-nemochonk-thermal.json) compare an instrumented baseline based on `45c0e0f` with revised [sparse selection](design.md#what-fits-where), MXFP4 expert kernels and short Q8 projections. Both used the same thermal counters. These measurements used lower targets than the [standard launcher](setup.md#thermal-management). A target starts cooling. Temperature can rise further before outstanding GPU work finishes.

### Long prompts

The [job-log test](#long-context-generation) took **419.2 seconds across four requests, down from 445.5**. All four 512-token answer hashes matched. The first line contained the correct code each time. Each build started on a fresh server with the hotspot set to 81 °C, the memory target at 83 °C and adaptive prefill pacing enabled. Each prompt reused zero tokens. The optimized build ran first.

| Input tokens | First text, s before → after | Decode, tok/s before → after | Cooling, s before → after | GPU energy, kJ before → after |
|---:|---:|---:|---:|---:|
| 65,536 | 20.96 → 19.84 | 137.3 → 148.9 | 6.41 → 6.16 | 5.27 → 5.19 |
| 131,072 | 45.04 → 43.16 | 134.1 → 147.5 | 11.96 → 12.18 | 10.55 → 10.53 |
| 262,144 | 100.99 → 95.19 | 86.9 → 97.5 | 28.86 → 27.75 | 21.62 → 21.40 |
| 523,776 | 257.34 → 241.34 | 65.6 → 68.0 | 96.53 → 90.62 | 42.79 → 40.94 |

Across the four requests, estimated GPU energy fell 2.7% even as average GPU power rose from 180 to 186 W. The average hotspot stayed at 76.8 °C. The independent monitor recorded peaks of 85 → 86 °C at the hotspot and 84 → 82 °C at memory. Each length was tested once per build. Cooling time varies with starting temperatures and fan speed.

The tests used the [AM4 profile](#am4-profile), `fast` prefill, a local expert profile, the Q8_0 draft head, vision support, eight slots and 4,872 initial resident experts. After [setting the model paths](setup.md), set `MOEON_EXPERT_PROFILE` to the same local profile for both builds. Set `MOEON_BIN` to the executable you want to test. Start each build separately with the GPU free. The following command uses the current service defaults for new measurements.

```sh
MOEON_CACHE_MIB=8192 \
  sh examples/am4-xtx.sh --context 524288 --kv-spill 4 --kv-window 32
```

At 83 °C with the same adaptive pacing, six [cold replays](#repeatable-http-measurements) per length gave median decode speeds of 154.6 → 158.6 tok/s at 4K and 160.5 → 171.9 at 16K. All 54 single- and multi-client responses matched, as did 12 cached edits. Both builds completed the two-client tool workflow. Across three eight-client bursts, total output divided by total burst time rose from 253.2 to 257.8 tok/s.

### Sustained coding and cooling

The [queue replay](#repeatable-http-measurements) ran on 3 fresh servers per build. Each server generated 49,152 tokens across six back-to-back responses. There was no prompt reuse. All request and response hashes, expert counters and draft acceptance counts matched. At equal targets, overall throughput changed by **-2.0%**. Active decode was 0.5% faster, while cooling took 10.2 seconds longer per series. The observed ranges of wall throughput overlap.

| Build and triggers | Series | Wall tok/s | Range | Active decode tok/s | Cooling s/series | GPU W | GPU J/output |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline 83/83 | 3 | 115.3 | 113.4–117.9 | 177.9 | 148.0 | 190.9 | 1.656 |
| Optimized 83/83 | 3 | 112.9 | 111.8–114.2 | 178.7 | 158.3 | 185.2 | 1.640 |
| Optimized 83/82 | 1 | 112.6 | – | 179.4 | 160.6 | 182.0 | 1.617 |
| Optimized 80/83 | 1 | 110.7 | – | 175.1 | 161.1 | 177.5 | 1.603 |

Trigger pairs give hotspot / memory in °C. Each lower setting was tested once. The repeated comparison used the order baseline, optimized, optimized, baseline, baseline, optimized. Wall speed uses total output divided by total series time. GPU means and energy cover the requests. Active decode excludes the first generated token and recorded decode pauses. See the [complete measurements](results/am4-nemochonk-thermal.json) for the per-request rates, temperatures and cooling triggers.

At 83/83 on the optimized build, the sixth answer took 35.1 seconds longer than the first on average (56.4 → 91.5 s). Cooling accounted for 31.1 seconds of the difference (89%). On the baseline it accounted for 29.7 of 33.5 seconds. The first baseline series began with memory at 62 °C. The other five series at 83/83 began at 64 °C.

**For long logs**, the optimized build reduced wait time with `MOEON_JUNCTION_C=81`, `MOEON_VRAM_C=83` and `MOEON_ADAPTIVE_PACING=1`.

The historical 80/83 run gave up 1.9% of throughput, used 2.3% less GPU energy per token and lowered the peak hotspot from 85 to 83 °C. For a smaller speed cost, 83/82 gave up 0.3% of throughput and cut the time at or above 84 °C memory from 4.87% to 0.58%. Peak memory was 84 °C at every setting. Each lower setting was tested once and started with memory 2 °C cooler than the optimized 83/83 runs.

To measure sustained coding at the service defaults, start the server as above. Run the client on the same host, adjusting the card number as needed.

```sh
python3 tools/replay.py --cases queue --tokens 8192 --rounds 6 --clients 1 \
  --run 68074500 --require-cold --pause 0 --gpu-card 1 > queue.json
```

### Checking the kernel changes

In fixed-state tests, mean active time per verification pass fell 2.6% over 4,200 pairs at 4K–131K and 4.4% over 1,728 pairs above 131K through 524K. These tests reserve different amounts of GPU memory to keep the history on the device. For elapsed time including cooling, the 95% resampling intervals for time saved include zero in both tests. A separate server comparison matched 8,951 decode steps from six HTTP requests with the kernel order reversed on the second run. Mean step time fell from 14.42 to 14.24 ms active and 19.08 to 18.64 ms including cooling.

Both [prefill profiles](setup.md#choosing-a-prefill-profile) matched 40,108,032 reference logits each. An interrupted append to a 196,608-token history matched 63,438,848 FP32 scores across 239 interruptions. See the [results](results/am4-nemochonk-thermal.json) for the batch widths, replay settings, GPU-only checks and timing intervals.

## Adaptive drafting for sampled replies

With [adaptive drafting](agents.md#checking-speculative-output) enabled, a single sampled request with an explicit `seed` can now check up to four guesses when the draft head is confident. The target model still samples each output token. Unseeded sampling keeps its two-token limit.

The [seeded comparison](results/am4-sampled-drafting.json) used Rust and Python coding prompts with up to 160 output tokens. Each temperature ran six times across the two prompts. All 18 messages and output lengths matched the previous build at `878f5f3`. Rates pool tokens after the first over decode time, including cooling. Source lookup was off.

| Temperature | Previous, tok/s | Adaptive, tok/s | Change |
|---:|---:|---:|---:|
| 0.6 | 94.7 | 97.5 | +3.0% |
| 1.0 | 82.2 | 86.5 | +5.2% |
| 1.3 | 41.3 | 46.7 | +13.0% |
| **All** | **63.9** | **69.4** | **+8.5%** |

A separate test on the new build rotated draft depths on four cached coding prompts at temperature 0.7 and seed 17. With a 128-token output limit, decode averaged 100.2 tok/s with drafting off, 135.8 at depth two and 155.7 with automatic depth. Automatic depth was faster than depth two in 11 of 12 pairs. All replies and finish reasons matched across depths.

Both tests used the [AM4 launcher](#am4-profile), fast prefill, a Q8_0 draft head with a 65,536-token vocabulary, a local expert profile and 4,872 resident experts at startup. Vision was enabled. The context limit was 524,288 tokens with 4 GiB of KV spill and an 8 GiB prompt cache. Hotspot, memory and CPU targets were 80, 83 and 85 °C. These measurements apply to seeded requests, which use GPU-only experts. Adding a seed to a request can change both speed and output.

Save the first command’s output on the previous build. On the new build, repeat it with `--compare` followed by the saved file path. Run the depth comparison on an idle server.

```sh
python3 tools/sampling.py --rounds 3 --pause 0.7 --tokens 160
python3 tools/draft.py --depths 0 2 auto --temperature 0.7 --seed 17 --rounds 3 --pause 0.7 --tokens 128
```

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

The [30 December replay](results/am4-v010-unpaced.json) ran Moeon v0.1.0 at `538b625`, [Pyroclast 0.6.3](results/am4-pyroclast-063.json) at `4342abb` and [llama.cpp b13762 on Vulkan](#llamacpp-on-vulkan). Moeon ran with the [thermal defaults](setup.md#thermal-management) from `d3e2cc0`. The increased-precision control used a lower GPU pacing target after two interrupted runs. Each server used eight slots, a 65,536-token context, the same [MXFP4_MOE shards](nemochonk.sha256) and the [Q8_0 draft head](setup.md#optional-multi-token-prediction).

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

Turning off pauses changed Moeon’s median prefill by −0.29% at 4K and +0.08% at 16K. Decode changed by +0.48% and −0.07%. Eight-client throughput rose by 1.29%. All 50 reply checks matched. The standard server spent just 9 ms cooling across the six long prefills and none during their decode. The rest of its 350 ms of cooling came from the API checks (301 ms) and concurrent bursts (39 ms).

With increased precision, the run with automatic pacing started warmer and used a lower cooling threshold. It spent 4.71 s cooling across the six long prefills and none during their decode. The run without pauses was 24.4% faster at 4K prefill and 32.8% faster at 16K. This comparison cannot isolate the cost of the default settings. All 50 reply checks matched between the two runs. Three of the 24 concurrent replies in each run differed from the earlier comparison.

Each pair used identical requests on fresh servers. The runs without pauses started cooler. Three rounds per server are too few to attribute a small difference to pacing. Both profiles passed all 12 API checks with pauses on and off. In a separate [fixed-history check](precision.md#quick-check-for-performance-changes), both test profiles reproduced their respective fixtures bit for bit across 12,845,056 FP32 logits, three greedy choices and 30 draft proposals.

In the initial pair of runs, median prefill and decode also differed by less than 1% at both prompt lengths. All 50 reply checks matched. The supervisor stopped one increased-precision attempt during its first 16K prefill. It also stopped one default-profile attempt when a retrieval request heated the GPU before its fans restarted. Those two attempts had cooling pauses disabled. With automatic pacing at the default target, the supervisor stopped two increased-precision runs during the third and fourth retrieval checks. The [report](results/am4-v010-unpaced.json) records the first pair and the incomplete attempts separately. The tables use only completed runs from the main comparison.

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

### Long-context generation

Use the following test on a fresh server with at least 524,288 positions. Each job log includes a six-digit code 5% of the way through. The model must put the code on the first line and then write a Python parser. The check verifies the input length and the first line. It hashes the visible response and does not execute or assess the parser.

```sh
python3 tools/context.py --lengths 65536 131072 262144 523776 --code-tokens 512 --marker 672432 --gpu-card 1 > long.json
```

Replace `1` with the local AMD GPU's card number or omit `--gpu-card` for a remote server. Confirm `timing.cache_n` is zero when comparing cold runs. Each record includes time to first text, decode speed, cooling time and the [optional GPU measurements](#repeatable-http-measurements) under `timing.gpu`. With `--edit`, these measurements cover only the initial generation. The top-level pause and usage counters include both turns.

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

## BetterBench

The [20-pass comparison](results/am4-v041-ttft.json) used the same server settings as the paired latency test. Each build ran the two phases once. The figures include cooling pauses.

| Engine | First token, ms | First answer, ms | Answers timed | Decode, tok/s | Best prefill, tok/s |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 205.8 | 199.5 | 145/160 | 134.1 | 2,772 |
| v0.4.1 candidate | 189.6 | 184.3 | 146/160 | 133.9 | 2,720 |

First-token latency improved by 7.8% and decode speed changed by less than 0.2%. Best sustained prefill was 1.9% lower. Both builds peaked at the 8K target, with about 6,000 actual input tokens. Reading included 74.7 s of cooling on v0.4.0 and 77.7 s on the candidate. The sampled prompts and outputs varied between runs.

### Run BetterBench

Use [BetterBench 26.12.2.2](https://github.com/GGZ14/BetterBench/tree/a8269df081461ad1eb520660bbeaf259850614ca) for sampled chat latency and prompt throughput. Install it once from the repository root with Python 3.10 or later, Git and pip.

```sh
python3 -m venv target/bench-env
target/bench-env/bin/python -m pip install 'git+https://github.com/GGZ14/BetterBench.git@a8269df081461ad1eb520660bbeaf259850614ca'
```

Run both phases against one idle, loaded server. Change `api` if your server uses a different address. The writing phase times 20 requests for each of eight tasks, followed by eight reading requests at each of four target lengths. The commands below save both phases in a fresh directory.

```sh
mkdir -p results
api=http://127.0.0.1:8080/v1
prefix=$(mktemp -d results/bb-XXXXXXXX)/nemochonk
printf '%s\n' '{"prefill_depths":[2000,8000,16000,32000]}' > "$prefix-config.json"
target/bench-env/bin/betterbench run --endpoint "$api" --model nemochonk \
  --decode --config "$prefix-config.json" --no-update-check --no-html --out "$prefix-writing.json"
target/bench-env/bin/betterbench run --endpoint "$api" --model nemochonk \
  --prefill --config "$prefix-config.json" --no-update-check --no-html --out "$prefix-reading.json"
python3 tools/score_betterbench.py "$prefix"
```

The [scorer](../tools/score_betterbench.py) follows [Pyroclast’s chart calculation](https://github.com/AlienTekOrigin/Pyroclast/blob/82942e4fb2477e46fd1f2fb4f3bb6503605f2f45/tools/readme_art.py#L472-L488). First-token latency and decode speed are weighted averages of six task medians. Chat and math have zero weight. The first token can be reasoning. The first-answer median includes only responses for which BetterBench identified an answer. Check `timed_answers` and `ended_in_reasoning` alongside it. BetterBench can mark a capped reply as `unknown_reasoning` when it sees no separate reasoning channel.

Prefill divides fresh tokens by time to first token for each request. The best prefill rate is the highest of four medians. Check the actual prompt lengths alongside the approximate targets. For three paired runs, supply all three prefixes to select the middle run by decode speed and keep its corresponding latency and prefill rates.

Add `--quick` to **both** commands to reproduce [Pyroclast’s five-pass workload](https://github.com/AlienTekOrigin/Pyroclast/tree/82942e4fb2477e46fd1f2fb4f3bb6503605f2f45/docs/bench-results/v0.7.6). BetterBench recommends this small sample for smoke tests. Different hardware, reasoning defaults and sampled replies affect the result. Use [fixed HTTP replays](#repeatable-http-measurements) to compare changes to the engine.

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

For fixed `queue` runs the whole-replay table includes the sustained wall rate and cooling totals. With `--gpu-card`, it also reports power and temperatures weighted by burst duration, peak temperatures and total GPU joules divided by generated tokens. Temperature changes are absolute differences in °C.

For decode, read `tokens_per_pass` alongside `decode_pass_ms`. The first counts output tokens after the first token per target pass, including accepted guesses. The second divides elapsed decode time by the number of passes. It includes drafting, verification, scheduling and cooling. A one-token reply has no decode pass. The report keeps the full `speculation` counts for each request and the draft settings in `usage`. When those counters are missing from older reports, the comparison omits the corresponding rates.

To measure ten minutes of continuous demand, run the following command on a fresh server. Each burst starts eight requests together and waits for every stream to finish. The next burst starts without a deliberate pause.

```sh
python3 tools/replay.py --duration-s 600 --clients 8 --tokens 128 --run 70639210 --require-cold > sustained.json
```

`--duration-s` defaults to `clients`. Use `--cases queue` for repeated single-client coding tasks. The replay stops submitting work at the deadline and lets the last burst finish. The `sustained.combined_tps` field divides actual generated tokens by the full elapsed time, including prompt processing, cooling, synchronization and stats requests. The median of the individual bursts can differ from this rate.

For a fixed comparison of sustained generation, run the same six tasks against each fresh server. Each asks for a Python and SQLite project with tests. The client hashes the output without executing it.

```sh
python3 tools/replay.py --cases queue --tokens 8192 --rounds 6 --pause 0 --run 68074500 --require-cold > queue.json
```

Running `queue` on its own also produces a `sustained` summary for fixed rounds. The wall rate includes any pauses requested between rounds. When every burst reports the same set of cooling triggers, `sustained.thermal_pause_by_trigger_s` totals the seconds for each trigger.

When running the client on the server host, add `--gpu-card 1` for `/sys/class/drm/card1`. Replace `1` with the inference GPU's card number. The client reads the local amdgpu `power1_average`, edge, junction and memory sensors about every 50 ms. Sampling is off by default. It always measures the client machine, even when `--base` points to a remote server.

The `gpu` object in each burst and at the top level reports time-weighted averages, sampled temperature peaks and estimated GPU energy. It covers the first request start through the last response in each burst, including input and cooling. Overlapping clients share one interval. The summary excludes gaps between bursts. `joules_per_token` divides this energy by all generated tokens, so compare workloads with similar input and output lengths. Short requests can have very few samples. The sensor measures GPU power only and individual readings can exceed the configured power cap.

When the driver exposes `gpu_busy_percent`, `gpu.mean.busy_pct` reports average GPU utilization. If any samples reach 95% utilization, `gpu.busy_95` reports how long those samples account for and the mean power and temperatures during that time.

Check `p99_gap_ms` and `max_gap_ms` for interruptions during a reply. They measure time between received chunks containing reasoning or visible text, excluding time to the first chunk. A chunk can include several tokens. Each case summary takes the median of the per-request values. Compare [cooling by trigger](setup.md#measuring-cooling-time) with the prefix cache sizes, `host_prefix_hits`, `host_prefix_stores` and `vram_experts` in `usage`. Moving a checkpoint to system RAM can preserve space for expert weights during later tasks.

| Case | Input tokens | Work |
| --- | ---: | --- |
| `short` | 44 | Explain a cache miss and write code |
| `code` | 1,058 | Process Rust declarations and begin a response |
| `4k` | 4,096 | Parse a job log, aggregate rows and write a test |
| `16k` | 16,360 | Repeat with a longer log |
| `clients` | Varies | Up to eight independent programming tasks released together |
| `queue` | 262 | Generate a task queue implementation in one long response (opt in) |
| `1m` | 1,048,448 | Opt in with `--context 1048576` and leave 128 positions for output |

The code request asks for one token. The short and log tests use low reasoning effort. `first_ms` includes the queue, prompt processing and time to the first text or reasoning delta. `visible_ms` is null if the reply contains no visible text. Use `--mtp-depth 0 --no-lookup` to measure direct decoding on a server with the draft head loaded.

See [request timings](setup.md#reading-request-timings) to separate cached work, active rates and cooling. Concurrent requests can share a pause. Compare `thermal_pause_s` before and after the batch instead of summing per-request waits.

### CPU pacing with the standard GPU settings

The [AM4 launcher](../examples/am4-xtx.sh) enables `MOEON_CPU_PACING=1` and selects the CPU target in the [thermal settings guide](setup.md#thermal-management). This requires the Ryzen `k10temp` sensor. Direct server launches in standard mode monitor the GPU and only add CPU pacing when requested. Use `/stats` to verify the effective thresholds and see cumulative cooling time. Fan curves and power limits remain under system control.

### Quiet operation

Run `MOEON_QUIET=1 sh examples/am4-xtx.sh` to space work according to sensor readings and fan speed. Quiet mode uses lower pause thresholds for GPU junction, edge and memory (69, 57 and 72 °C) and pauses at 67 °C on the CPU until it falls below 66 °C. These thresholds apply in quiet mode even if you set a higher target. The [monitor](../crates/moeon-core/src/thermal.rs) also adds short rests before a threshold is reached. Include this time in comparisons.

## Earlier measurements

The [original performance notebook at `538b625`](https://github.com/tuukka-miettinen/moeon/blob/538b6256d1f5192a5bbe249af530f9d2b01407f6/docs/performance.md) and its [raw results](https://github.com/tuukka-miettinen/moeon/tree/538b6256d1f5192a5bbe249af530f9d2b01407f6/docs/results) preserve the earlier kernel trials, placement experiments and pre-release HTTP runs with their original settings. Use the [current tuning procedure](optimizations.md#between-optimizations) for a new comparison.
