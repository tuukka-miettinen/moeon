# AM4 optimization handoff · 30 December 2026

This handoff records the v0.1.0 preview. For the current release, see the [changelog](../CHANGELOG.md) and [AM4 benchmarks](../README.md#speed-on-am4).

The preview added [per-conversation attention filtering](performance.md#mixed-long-context-edits) in `9205c23` and [opt-in adaptive pacing](#adaptive-thermal-pacing) in `1e531dd`. The standard settings keep the GPU thresholds from `d3e2cc0` and the [scaled Q8 correction](precision.md#scaled-q8-in-the-default-profile) from `f4c1219`. Preserve the `fast-scaled-q8` replay ID for Moeon and the existing baselines for Moeon (increased precision) and FP32. The [release checklist](release-plan.md) tracks verification. The next experiments focused on sustained 16K prefill.

The priority is responsive coding in Pi and Hermes. Aim for **5,000 prefill tok/s and 160 decode tok/s** in the median single-client HTTP request at **both** 4K and 16K, including cooling. Preserve correctness, time to first visible text, streaming latency and throughput with two, four and eight clients. Track cached edits separately. A short edit and a full cold prefill have very different costs.

<a id="what-the-latest-build-does"></a>

<a id="starting-point-for-v011"></a>

## Baseline after the v0.1.0 preview

On the [30 December comparison](performance.md#engine-comparison-on-am4), the standard AM4 server with a Q8_0 draft head and local expert profile reached **5,132 prefill and 154.3 decode tok/s at 4K** and **5,125 prefill and 155.4 decode tok/s at 16K**. The eight-client bursts reached 298.1 tok/s combined. These are medians of three rounds. The six long requests spent 9 ms cooling during prefill and zero during decode. Reaching 160 tok/s on these prompts requires about 3.7% faster decode at 4K and 2.9% at 16K. Start with draft acceptance and time per verification pass.

The [128-token replay](performance.md#http-replay-with-the-new-thermal-defaults) met both targets. Rounds 4–6 reached 5,199 prefill and 167.6 decode tok/s at 4K and 5,087 prefill and 171.3 decode tok/s at 16K, including cooling. These answers used all 128 tokens on reasoning. The cross-engine test allows 512 output tokens and uses different prompts. Keep the two baselines separate.

The [release build](results/am4-v010-thermal.json) matched all 24 uncached request and reply hashes and four follow-ups across three replays. A repeat of the 16K prompt restored every position and took 20 ms to the first reasoning token. For bitwise arithmetic checks, use [the frozen captures](results/am4-v010-parity.json) and the `fast-scaled-q8` fixture.

### Adaptive thermal pacing

**Experimental, off by default.** Enable `MOEON_ADAPTIVE_PACING=1` for [extra prefill checkpoints](setup.md#thermal-management) during fan startup and near the hotspot threshold. The option changes when Moeon can sample the sensors. The normal cooling thresholds, stop conditions, power cap and short decode path stay in place.

The [fixed-input stress test](results/am4-mixed-pacing.json) used a lower GPU target to trigger cooling on 16,360-token prompts. Maximum observed overshoot above the prefill threshold fell from 5 °C to 3 °C. Median wall throughput fell from 4,017 to 3,860 tok/s. The run interleaved five controls and two trials of this policy with other prototypes. The small sample supports keeping the option experimental. All seven score hashes matched.

Test whether recent changes in junction temperature, fan speed and batch duration can guide the prefill margin. Alternate builds on the same host with the same power cap, starting temperature range and idle interval. Include warm starts and sustained 16K prompts. Preserve the two alternating fences in `445cf61` and the short-batch sensor overlap in `4287a64`. Unbounded queues have previously tripped the independent GPU guard. Keep fan startup handling, all emergency stops and the 283 W cap in place.

Include a burst of short calls followed by a retrieval request. On 30 December, one such request reached the independent guard's zero-RPM cutoff with cooling pauses disabled. The standard server spent 175 ms cooling on that request and completed it. Check fan startup separately from long, continuous GPU loads. Record active time, cooling time, first visible text, throughput and any interrupted runs. Keep incomplete measurements out of rate tables. Check cached tool turns and concurrent replies as well.

## Reproduce the baseline

Follow [setup](setup.md) and set `MOEON_MODEL` and `MOEON_MTP` to the matching local files. Use an idle GPU and the same local expert histogram for comparisons. The [current replay](performance.md#http-replay-with-the-new-thermal-defaults) used the AM4 launcher, 174 hot experts per routed layer, batch 16,384, a 512 MiB prefix cache and an 85 °C CPU target. Leave hardware power, fan controls and thermal guards in place.

```sh
cargo build --locked --release --bin moeon
unset MOEON_JUNCTION_C
MOEON_CACHE_MIB=512 sh examples/am4-xtx.sh --context 65536
```

For six rounds, start a fresh server and use [the second replay command](performance.md#reproduce-the-128-token-replay). For the three-round run with follow-ups, run the commands below in another terminal once `/health` is ready. The second command reuses the last 16K marker and also checks a one-token response and a two-client burst.

```sh
python3 tools/replay.py --cases 4k 16k --tokens 128 --rounds 3 --run 31014323 --clients 2 --pause 1 --require-cold
python3 tools/replay.py --cases 16k code clients --tokens 32 --rounds 1 --run 31014325 --clients 2 --pause 1
```

Check `cache_n`, `prompt_n`, `shared_n`, `decode_passes` and `speculation` in HTTP timings. In the replay report check `first_ms` separately from `visible_ms`. Use the change in `/stats` field `thermal_pause_s` for a batch because clients can share the same wait.

## Next experiments

1. **Decode on coding turns.** Compare automatic depth with target-only and fixed depth three. Keep `MOEON_MTP_VOCAB=65536` as the baseline. Smaller vocabularies lost accepted proposals on the fixed continuation and larger ones increased draft time. Use the per-pass metrics in [HTTP replay](performance.md#repeatable-http-measurements) and repeat [mixed draft tests](agents.md#verify-drafting) and [Pi and Hermes workflows](agents.md#client-and-workflow-checks).
2. **Long mixed batches.** [Exact index filtering](../crates/moeon-core/src/engine/screen.rs) now runs per conversation. The [mixed append check](performance.md#mixed-long-context-edits) used a shared 245,760-token prefix. Next measure independent live histories with asynchronous tool returns. Compare time to first visible text, KV traffic and retained prefix length. Keep expert placement fixed for arithmetic checks.
3. **Prefill.** Collect a fresh trace on the current default profile before prioritizing kernels. Separate Q8 dense projections, MXFP4 expert tiles, tiled attention and the recurrent pass. Earlier timing breakdowns predate scaled Q8. Use the [optimization checklist](optimizations.md#between-optimizations) to check each change in isolation.

## Accuracy boundary

The [independent 12-text test](precision.md#scaled-q8-in-the-default-profile) passed both prefill and decode. The [30 development texts](precision.md#results-on-30-texts) include a cross-check where the previous default missed the decode KL limit. Preserve all [frozen inputs](results/am4-scaled-validation-inputs.json) for verification. Keep them out of tuning and use new independent material for a future numerical correction. Speed changes must preserve every logit, greedy choice and draft proposal within each profile.

## Million-token sessions, images and concurrency

For **Pi**, set `contextWindow` to the server's `max_ctx`. For **Hermes**, match `context_length`. At 1,000,000 positions the maximum configuration leaves 48,576 positions for messages, tool results and output. A restart, cache eviction or rewritten system prompt can force a long prefill.

- Follow the [full-window commands](setup.md#retaining-a-million-token-conversation) on a fresh server. Keep that server running for the edit, four branches and Rust draft check. The [v0.1.0 results](performance.md#full-window-retrieval-and-edits) cover one synthetic API log. Real million-token coding sessions and comprehension remain unmeasured.
- The [separate capacity run](results/am4-capacity-82.json) filled 1,048,448 cold inputs plus 128 reasoning tokens and produced no visible reply. Use the retrieval test above to check correctness.
- Repeat the [image checks](performance.md#image-prompts-and-draft-verification) with the projector loaded. To test images after a full-window history, load the projector **before** priming the same log and run `python3 tools/vision.py --history 1048320 --marker 418023 --reuse-history`. The 32K image checks did not cover a full-window history.
- For shared histories, rerun the [shorter branch tests](setup.md#testing-shorter-branches) and compare `shared_n`, time to first text and spill traffic. The [grouped append results](results/am4-grouped.json) record the original multi-client workload.

## Before committing another change

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --locked --workspace
cargo test --locked --example precision
cargo test --locked --workspace --features fp32
cargo test --locked --workspace edits_reuse_text_without_changing_token_ids -- --ignored
python3 -B -m unittest discover -s tools
git diff --check
```

The ignored test needs `MOEON_MODEL`. Repeat the affected GPU checks in addition to the tests above. For scaled Q8, include `cargo run --release --locked --example levels` and the [quick checks for both profiles](precision.md#quick-check-for-performance-changes). Keep machine-specific experiments, model files and local fixtures outside the source archive.
