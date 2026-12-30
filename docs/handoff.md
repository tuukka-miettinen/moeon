# AM4 optimization handoff · 30 December 2026

Start from `a77dc71` or later. The last inference change was `e3c082f`. The timing change in `a77dc71` lets you measure how much cooling each phase incurred. Fast prefill remains the default. Use `--prefill accurate` for the validated arithmetic. The experimental Q8 correction below is still outside the serving build.

The priority is responsive coding in Pi and Hermes. Aim for **5,000 prefill tok/s and 160 decode tok/s** in the median single-client HTTP request at **both** 4K and 16K, including cooling. Preserve correctness, time to first visible text, streaming latency and throughput with two, four and eight clients. Track cached edits separately. A short edit and a full cold prefill have very different costs.

## What the latest build does

The [three-round HTTP replay](results/am4-http-phases.json) used a Ryzen 7 5700X, 96 GiB DDR4, a 24 GiB RX 7900 XTX capped at 283 W, NemoChonk MXFP4_MOE, Q8_0 MTP and fast prefill. Each request started with zero cached tokens. Active rates subtract just the cooling recorded during that phase.

| Input | Prefill wall / active, tok/s | Decode wall / active, tok/s | Prefill / decode cooling | Time to first token |
|---:|---:|---:|---:|---:|
| 4,096 | 3,740 / 5,045 | 139.8 / 164.5 | 263 / 116 ms | 1.12 s |
| 16,360 | 3,653 / 4,838 | 144.1 / 167.2 | 1,097 / 134 ms | 4.50 s |

**Both wall targets remain open.** Even excluding cooling, 16K prefill needs about 3.3% more throughput. These prompts spent their 128-token allowance on reasoning. Use the [agent checks](agents.md#client-and-workflow-checks) to measure useful replies and tool calls.

The [earlier 5K result](results/am4-dcca809.json) was real. At `dcca809` the older suite measured 5,023.5 and 5,087.9 prefill tok/s, with 147.1 and 149.8 decode tok/s. That suite used different requests and generation lengths. The [fixed-input kernel replay](results/am4-prefill-pairs.json) at `a04e938` measured 5,139 and 4,931 active prefill tok/s. Keep those series separate from the table above.

## Reproduce the baseline

Follow [setup](setup.md) and set `MOEON_MODEL` and `MOEON_MTP` to the matching local files. Use an idle GPU. These measurements used the AM4 launcher, 174 hot experts per routed layer, batch 16,384, 512 MiB prefix cache, 84 °C junction target and 85 °C CPU target. The launcher's default GPU target is 79 °C. Leave hardware power, fan controls and thermal guards in place.

```sh
cargo build --locked --release --bin moeon
MOEON_JUNCTION_C=84 MOEON_CACHE_MIB=512 sh examples/am4-xtx.sh --context 65536
```

In another terminal, after `/health` is ready, run the following against the fresh server. The first command alternates sizes and increments the prompt marker each round. The second deliberately reuses the last 16K marker. It also checks a one-token response and a two-client burst.

```sh
python3 tools/replay.py --cases 4k 16k --tokens 128 --rounds 3 --run 31014323 --clients 2 --pause 1 --require-cold
python3 tools/replay.py --cases 16k code clients --tokens 32 --rounds 1 --run 31014325 --clients 2 --pause 1
```

The repeated prompt restored all 16,360 positions and reached the first reasoning token in 18 ms. Inspect `cache_n`, `prompt_n`, `shared_n`, `decode_passes` and `speculation` in HTTP timings. In the replay report check `first_ms` separately from `visible_ms`. Use the change in `/stats` field `thermal_pause_s` for a batch because clients can overlap the same wait.

## Resume in this order

1. **Isolate cooling from computation.** Compare `dcca809`, that build with only [the thermal change](../crates/moeon-core/src/thermal.rs) from `4da23cd`, then the current build. Use the same client, requests, placement, draft settings and server startup state. Repeat in reverse order. Record starting junction and memory temperatures, pauses, request and answer digests, draft acceptances and expert transfers. The thermal change limits queued GPU work between sensor checks. Keep external safeguards active. Comparing the old and new builds alone cannot isolate its effect.
2. **Finish the independent accuracy check.** Use the frozen inputs below before tuning on any more texts. Keep the candidate separate until both quality and speed are established.
3. **Improve decode on varied coding turns.** Compare automatic depth to target-only and fixed depth three. Measure accepted proposals per target pass, draft cost, first visible token and gaps while streaming. The next local experiment compares 65,536, 32,768 and 16,384 draft vocabulary entries using synthetic coding fixtures. Validate any policy on different prompts with source lookup enabled and disabled. Rerun two-, four- and eight-client checks and [Pi and Hermes](agents.md).
4. **Test long mixed batches.** The next prototype applies the exact index filtering in [screen.rs](../crates/moeon-core/src/engine/screen.rs) separately to each sequence. Check packed row offsets, fresh FP32 keys, causal cutoffs, ties, rollback and the full-search fallback. Compare solo and mixed appends to a 245,760-token history. Test both spilled and resident KV. The prototype still needs compilation and correctness checks.

## Accuracy boundary

For a speed change, [save a quick baseline for each profile](optimizations.md#between-optimizations) before editing and compare with the same placement and batch boundaries afterwards. At `e3c082f`, each profile matched its own 12,845,056 FP32 logits, three greedy choices and 30 draft proposals. The spill check matched 3,932,160 scores and three proposals. [Long interruption testing](performance.md#adding-tokens-to-a-245760-token-history) matched 63,438,848 scores and three proposals across 239 interruptions.

For a numerical change, use the [FP64 and paired loss rules](precision.md#accuracy-requirements). The initial fast profile missed one four-text decode cross-check at 0.00050768 mean KL against the 0.0005 limit. Its aggregate hides the miss.

| 30 development texts, 11,520 positions per mode | Prefill top-1 matches | Decode top-1 matches | Prefill mean KL | Decode mean KL |
|---|---:|---:|---:|---:|
| Current fast arithmetic | 11,451 | 11,453 | 0.000356 | 0.000339 |
| Experimental scaled Q8 | 11,454 | 11,464 | 0.000304 | 0.000270 |

The candidate applies each 32-value Q8 scale in FP32 after accumulating two activation fragments against exact levels. It affects selected prompt projections in layers 0–15. The [six development groups](results/am4-scaled-development.json) met the top-1, KL and mean paired-loss limits. Several small groups exceeded the paired-loss margin after adding two standard errors. Preliminary timings showed a roughly 1–1.5% active prefill cost.

The [12 independent texts, token hashes and arithmetic](results/am4-scaled-validation-inputs.json) were frozen in `18d46c7`. The independent run is pending. Reproduce the baseline at `223035d`, use one OpenBLAS thread for the CPU reference and capture each text in a fresh process with `--hot 166 --batch 16384 --prefill fast`. Use [compare](precision.md#comparing-captures) with `--check-accuracy --independent` across all twelve texts once per mode. Require ≥99% top-1 agreement, mean KL ≤0.0005, paired loss increase ≤0.002 nats/token and document mean plus two standard errors ≤0.002. Require independent evidence of improvement. Keep those texts out of further tuning.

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

- [Retrieval](performance.md#full-window-retrieval-and-edits) at `61d7255` took 9 min 32 s cold. The edit reused 1,048,064 positions, processed 258 new positions and returned correct visible text in 645 ms. Four branches all answered correctly in 3.89 s. This synthetic API test leaves real million-token Pi sessions and code comprehension unmeasured.
- [Rust generation](results/am4-long-draft.json) on that log produced the same 128 tokens at 47.5 tok/s with drafting off, 67.2 at depth three and 79.2 at automatic depth. [Mixed draft batches](results/am4-mixed-draft.json) matched all 36 solo replies.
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

The ignored test needs `MOEON_MODEL`. Repeat the affected GPU checks in addition to the tests above. This checkout also has untracked, machine-specific experiment notes under `target/am4-dec29/handoff/README.md`. They depend on local binaries and model files and can disappear on a clean build. The commands and data linked here are the portable starting point.
