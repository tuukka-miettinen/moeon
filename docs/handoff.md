# AM4 optimization handoff · 30 December 2026

The v0.1.0 engine at `d3e2cc0` updates the GPU thresholds from the `07cb3e8` benchmark baseline. It includes the [scaled Q8 correction](precision.md#scaled-q8-in-the-default-profile) in the default prefill profile from `f4c1219`. Preserve the `fast-scaled-q8` replay ID for Moeon and the existing baselines for Moeon (increased precision) and FP32. The [release checklist](release-plan.md) tracks verification. Sustained 16K thermal tuning is planned for **v0.1.1**.

The priority is responsive coding in Pi and Hermes. Aim for **5,000 prefill tok/s and 160 decode tok/s** in the median single-client HTTP request at **both** 4K and 16K, including cooling. Preserve correctness, time to first visible text, streaming latency and throughput with two, four and eight clients. Track cached edits separately. A short edit and a full cold prefill have very different costs.

<a id="what-the-latest-build-does"></a>

## Starting point for v0.1.1

With the local expert profile and Q8_0 draft head, [rounds 4–6 at the new defaults](performance.md#http-replay-with-the-new-thermal-defaults) reached **5,199 prefill and 167.6 decode tok/s at 4K** and **5,087 prefill and 171.3 decode tok/s at 16K** including cooling. The [earlier 84 °C run](performance.md#v010-source-preview) started 5 °C warmer and reached 4,074 and 3,952 wall prefill tok/s. Repeat at matched starting temperatures before attributing a speedup to the new defaults. Keep the 283 W cap and separate cooling from active time.

The [rebuilt Moeon binary with the default profile](results/am4-v010-release.json) matched all ten request and reply hashes from the three-round run and its follow-ups. For an arithmetic comparison, use [the frozen captures](results/am4-v010-parity.json) and the `fast-scaled-q8` fixture. Earlier builds of the default profile use different arithmetic.

### Adaptive thermal pacing

**Planned for v0.1.1.** With the GPU fans running, the [default hotspot target](setup.md#thermal-management) is 90 °C and large prefills pause at 86 °C. The earlier benchmarks used lower targets with a 3 °C margin. Cooling took 204 ms across 12 requests in the [90 °C replay](results/am4-v010-thermal.json) and 6.40 s in the [84 °C replay](results/am4-v010-http.json). The server recorded peaks of 86 °C and 87 °C respectively. Neither run paused during decode.

Test whether recent changes in junction temperature, fan speed and batch duration can guide the prefill margin. Allow extra time to cool when the hotspot rises quickly. Compare the candidate with the fixed margin at the same target, including warm starts and sustained 16K prompts. Preserve the queue bound, fan startup thresholds, independent temperature stops and hardware settings.

Use the [baseline replay](#reproduce-the-baseline) to compare wall throughput, cooling time, peak temperatures and first-token latency. Check cached tool turns and concurrent replies as well. Keep the existing [accuracy requirements](precision.md#accuracy-requirements).

## Before scaled Q8 at 4287a64

Two changes reduced the cost of thermal checks. `445cf61` bounds queued work with two alternating fences during active-fan prefill. `4287a64` overlaps short-batch sensor reads with running GPU work. These results use the original default arithmetic.

The [baseline three-round HTTP replay at `a77dc71`](results/am4-http-phases.json) and the follow-up replays at `4287a64` used a Ryzen 7 5700X, 96 GiB DDR4, a 24 GiB RX 7900 XTX capped at 283 W, NemoChonk MXFP4_MOE, Q8_0 MTP and the default prefill profile. Each request started with zero cached tokens. Active rates subtract just the cooling recorded during that phase. All 10 cold and follow-up response digests at `4287a64` matched `a77dc71` bit for bit.

| Build / thermal state | Input | Prefill wall / active, tok/s | Decode wall / active, tok/s | Prefill / decode cooling | Time to first token | Peak junction |
|---|---:|---:|---:|---:|---:|---:|
| `a77dc71` (baseline) | 4,096 | 3,740 / 5,045 | 139.8 / 164.5 | 263 / 116 ms | 1.12 s | 87 °C |
| `a77dc71` (baseline) | 16,360 | 3,653 / 4,838 | 144.1 / 167.2 | 1,097 / 134 ms | 4.50 s | 87 °C |
| `4287a64` (cold 3-round, start 37/44/48 °C) | 4,096 | 5,256 / 5,256 | 164.6 / 164.6 | 0 / 0 ms | 0.79 s | 80 °C |
| `4287a64` (cold 3-round, start 37/44/48 °C) | 16,360 | 5,220 / 5,220 | 166.6 / 166.6 | 0 / 0 ms | 3.17 s | 80 °C |
| `4287a64` (6-round warm, rounds 4–6 heat-soaked) | 4,096 | 5,248 / 5,285 | 167.3 / 167.3 | 5 / 0 ms | 0.80 s | 85 °C |
| `4287a64` (6-round warm, rounds 4–6 heat-soaked) | 16,360 | 4,357 / 5,266 | 177.3 / 177.3 | 650 / 0 ms | 3.77 s | 85 °C |

At `4287a64`, active prefill exceeded 5,200 tok/s at both lengths. Decode cleared 160 tok/s including cooling. Sustained 16K wall prefill reached 4,357 tok/s, with 650 ms of cooling. These prompts spent their 128-token allowance on reasoning. Use the [agent checks](agents.md#client-and-workflow-checks) to measure useful replies and tool calls.

The [earlier 5K result](results/am4-dcca809.json) was real. At `dcca809` the older suite measured 5,023.5 and 5,087.9 prefill tok/s, with 147.1 and 149.8 decode tok/s. That suite used different requests and generation lengths. The [fixed-input kernel replay](results/am4-prefill-pairs.json) at `a04e938` measured 5,139 and 4,931 active prefill tok/s. Keep those series separate from the table above.

## Reproduce the baseline

Follow [setup](setup.md) and set `MOEON_MODEL` and `MOEON_MTP` to the matching local files. Use an idle GPU and the same local expert histogram for comparisons. The [current replay](performance.md#http-replay-with-the-new-thermal-defaults) used the AM4 launcher, 174 hot experts per routed layer, batch 16,384, a 512 MiB prefix cache and an 85 °C CPU target. Leave hardware power, fan controls and thermal guards in place.

```sh
cargo build --locked --release --bin moeon
unset MOEON_JUNCTION_C
MOEON_CACHE_MIB=512 sh examples/am4-xtx.sh --context 65536
```

To reproduce the earlier 84 °C and 81 °C hotspot thresholds, set `MOEON_JUNCTION_C=84` on the launcher command. For the six-round protocol, start a fresh server and use [the second replay command](performance.md#v010-source-preview).

In another terminal, after `/health` is ready, run the following against the fresh server. The first command alternates sizes and increments the prompt marker each round. The second deliberately reuses the last 16K marker. It also checks a one-token response and a two-client burst.

```sh
python3 tools/replay.py --cases 4k 16k --tokens 128 --rounds 3 --run 31014323 --clients 2 --pause 1 --require-cold
python3 tools/replay.py --cases 16k code clients --tokens 32 --rounds 1 --run 31014325 --clients 2 --pause 1
```

The repeated prompt restored all 16,360 positions and reached the first reasoning token in 18 ms. Inspect `cache_n`, `prompt_n`, `shared_n`, `decode_passes` and `speculation` in HTTP timings. In the replay report check `first_ms` separately from `visible_ms`. Use the change in `/stats` field `thermal_pause_s` for a batch because clients can overlap the same wait.

## Completed investigations and next steps

1. **Thermal isolation.** The comparison covered `dcca809`, the same build with `4da23cd`’s `thermal.rs`, and `a77dc71` in both orders at `MOEON_JUNCTION_C=84`. Unbounded queuing on the warm GPU reached the external 89 °C stop. Alternating stream drains kept the peak at 85 °C but added about 28 ms active at 4K and 88 ms at 16K. Compensated MQA in `a77dc71` added another 50 ms at 16K. The two fences in `445cf61` limited the queue to one checkpoint without those active-fan drains. Peak junction was 85 °C across six consecutive 4K and 16K rounds.
2. **Scaled Q8 integration for v0.1.0.** The [independent 12-text evaluation](results/am4-scaled-validation.json) passed both prefill and decode. The release uses the faster implementation of that arithmetic. Preserve the [frozen inputs](results/am4-scaled-validation-inputs.json) for verification. Keep development experiments separate.
3. **v0.1.1 follow-up.** Check whether 16K wall prefill stays above 5,000 tok/s and decode above 160 tok/s across warmer starts and longer sessions. Before scaled Q8, at 4,097 tokens (`762 ms` active), the largest remaining active prefill blocks were Q8 dense GEMMs (`panel24`/`panel_up24`/`gdp_prepare`, ~305 ms, already near 100–115 TF/s WMMA peak), MXFP4 MoE tiles (`tile_experts`, ~195 ms), tiled MQA (`mqa_sum4`, ~57 ms at 4K, ~230+ ms at 16K with 3×-WMMA compensated MQA and `mqa_sum4` is register-bound at `V=4`), and `delta_long` (~48 ms). For decode on varied coding turns, compare automatic depth to target-only and fixed depth three, test `MOEON_MTP_VOCAB` (`65536` / `32768` / `16384`) on synthetic coding fixtures with source lookup on/off, and rerun 2/4/8-client and [Pi and Hermes](agents.md) checks.
4. **Test long mixed batches.** The next prototype applies the exact index filtering in [screen.rs](../crates/moeon-core/src/engine/screen.rs) separately to each sequence. Check packed row offsets, fresh FP32 keys, causal cutoffs, ties, rollback and the full-search fallback. Compare solo and mixed appends to a 245,760-token history. Test both spilled and resident KV. The prototype still needs compilation and correctness checks.

## Accuracy boundary

For a speed change, [save a quick baseline for each profile](optimizations.md#between-optimizations) before editing and compare with the same placement and batch boundaries afterwards. At `e3c082f`, each profile matched its own 12,845,056 FP32 logits, three greedy choices and 30 draft proposals. The spill check matched 3,932,160 scores and three proposals. [Long interruption testing](performance.md#adding-tokens-to-a-245760-token-history) matched 63,438,848 scores and three proposals across 239 interruptions.

For a numerical change, use the [FP64 and paired loss rules](precision.md#accuracy-requirements). The original default profile missed one four-text decode cross-check at 0.00050768 mean KL against the 0.0005 limit. Its aggregate hides the miss.

| 30 development texts, 11,520 positions per mode | Prefill top-1 matches | Decode top-1 matches | Prefill mean KL | Decode mean KL |
|---|---:|---:|---:|---:|
| Original default arithmetic | 11,451 | 11,453 | 0.000356 | 0.000339 |
| Scaled Q8 in v0.1.0 | 11,454 | 11,464 | 0.000304 | 0.000270 |

The default Moeon profile applies each 32-value Q8 scale in FP32 after accumulating two activation fragments against exact levels. It affects selected prompt projections in layers 0–15. The [six development groups](results/am4-scaled-development.json) met the top-1, KL and mean paired-loss limits. Several small groups exceeded the paired-loss margin after adding two standard errors. Prototype timings showed a roughly 1–1.5% active prefill cost.

The [12 independent texts, token hashes and arithmetic](results/am4-scaled-validation-inputs.json) frozen in `18d46c7` have now been validated against the default profile at `223035d` (`--hot 166 --batch 16384 --prefill fast`, one OpenBLAS thread for FP64, fresh process per text and mode). Both modes passed `precision compare --check-accuracy --independent` ([full results](results/am4-scaled-validation.json)): prefill matched 4,581/4,608 FP64 choices (99.41% vs 4,570 baseline), mean KL 0.000221 ± 0.000013 (−0.000074 vs baseline, lower on 9/12 texts), paired loss +0.000261 ± 0.000579 nats/token (document mean + 2 SE = +0.001419 ≤ +0.002); decode matched 4,584/4,608 (99.48% vs 4,579 baseline), mean KL 0.000193 ± 0.000010 (−0.000104 vs baseline, lower on 9/12 texts), paired loss −0.000135 ± 0.000572 nats/token (document mean + 2 SE = +0.001009 ≤ +0.002). Keep those texts out of further tuning.

## Million-token sessions, images and concurrency

For **Pi**, set `contextWindow` to the server's `max_ctx`. For **Hermes**, match `context_length`. Keep the process running and the start of the conversation stable. At 1,000,000 positions there are 48,576 positions left for new messages, tool results and output. A restart, cache eviction or rewritten system prompt can force a long prefill. The default 512 MiB prefix cache cannot retain the full window.

```sh
MOEON_JUNCTION_C=82 MOEON_CACHE_MIB=16384 sh examples/am4-xtx.sh --context 1048576 --kv-spill 8 --kv-window 32
```

This configuration permits up to 8 GiB of pinned host KV and keeps at least 131,072 recent positions on the GPU. The 16 GiB prefix retention budget counts shared pages. Check available RAM before launch. The 82 °C setting follows a capacity run that reached the external 89 °C stop at an 84 °C target. The [completed retry](results/am4-capacity-82.json) also used a newer build. Never bypass a guard to finish a run.

From a second terminal, leave the same server up for all three checks.

```sh
python3 tools/context.py --lengths 1048320 --marker 418023 --percent 5 --edit
python3 tools/branches.py --marker 418023 --history 1048320 --reuse-history --length 1048448 --clients 4
python3 tools/draft.py --marker 418023 --history 1048320 --cases rust --depths 0 3 auto --rounds 1
```

- [Retrieval on v0.1.0](performance.md#full-window-retrieval-and-edits) took 9 min 29 s cold. The edit reused 1,048,064 positions, processed 258 new positions and returned correct visible text in 615 ms. Four branches all answered correctly in 3.73 s. This synthetic API test leaves real million-token Pi sessions and code comprehension unmeasured.
- [Rust generation on v0.1.0](results/am4-v010-release.json) produced the same 128 tokens and finish reason at 50.1 tok/s with drafting off, 73.1 at depth three and 84.9 at automatic depth. Automatic depth accepted 75 of 102 proposals. Junction reached 88 °C during the full sequence. The [release checks with mixed draft settings](results/am4-v010-agents.json) also matched all 28 solo replies at shorter lengths.
- [Capacity](results/am4-capacity-82.json) at `e3c082f` reached 1,048,448 cold inputs plus 128 reasoning tokens at 1,812 prefill and 64.0 decode tok/s. It produced no visible reply. Use the retrieval test above for end-to-end correctness.
- [Grouped appends and checkpoint retention](results/am4-grouped.json) reduced six concurrent bursts from 43.71 to 17.37 s. All 30 replies on the new build were correct. [Exact rescoring](results/am4-rescore.json) reduced a 16,384-token extension after 245,760 positions from 6.498 to 5.980 s.
- With the [BF16 projector](setup.md#image-input), a 32K log plus red and blue images passed four checks across draft depths zero and three. The repeats restored all 32,852 positions. Check images after a full-window history separately. Use `tools/vision.py --history 1048320 --marker 418023 --reuse-history` on a server that loaded the projector before priming the same log.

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
