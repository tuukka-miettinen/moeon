# Optimizing Moeon on AM4

The primary platform is AMD Socket AM4 with DDR4 and a single Radeon RX 7900 XTX. The Uncensored MXFP4_MOE NemoChonk benchmarks run on a Ryzen 7 5700X, 96 GiB of DDR4-3200 and an X570 board. See [how the engine works](design.md) for the execution order. Options apply at server startup unless a request parameter is shown.

## Performance plan for AM4

Follow the [accuracy rule](../README.md#accuracy-first) for every optimization. Keep separate baselines for [the two Moeon prefill profiles](setup.md#choosing-a-prefill-profile). Within each profile, passing the [FP64 accuracy checks](precision.md#accuracy-requirements) never excuses a changed logit, greedy choice or draft proposal in a speed optimization. Use the [quick replay](precision.md#quick-check-for-performance-changes) on each iteration. Before merging, use `compare --exact` against the unchanged build for affected workloads, then check proposals and live replies.

### Between optimizations

Start from the reviewed build with an idle GPU. Fix the model, draft head, expert profile, worker settings, batch size and cooling targets. Record the revision and save [one local fixture per profile](precision.md#quick-check-for-performance-changes) before editing. The commands below assume `MOEON_MODEL` and `MOEON_MTP` are set. Use the same environment for both runs.

Use the [scaled Q8 baseline](precision.md#scaled-q8-in-the-default-profile) for v0.1.0 replays of the default profile. The previous default fixture has a different profile ID. For changes to Q8 packing, also run `cargo run --locked --release --example levels` on the idle GPU. It checks all four projection shapes against a direct WMMA implementation and samples FP64 dot products.

```sh
mkdir -p results
git rev-parse HEAD
for profile in fast accurate
do
    cargo run --locked --release --example precision -- quick --prefill "$profile" --save "results/quick-$profile.bin"
done
```

Change one thing at a time. Test the comparison code without loading weights, then run the bitwise replay after every change with the server stopped.

```sh
cargo test --locked --example precision
python3 -m unittest discover -s tools
for profile in fast accurate
do
    cargo run --locked --release --example precision -- quick --prefill "$profile" --check "results/quick-$profile.bin"
done
```

Expect 12,845,056 bit-identical FP32 logits, three greedy choices and 30 draft proposals with MTP. **Stop on the first mismatch.** Check the inputs, settings and starting placement, then isolate the change. Never regenerate the baseline to clear a failure.

The [timed replay](precision.md#quick-check-for-performance-changes) takes about 39 seconds including model load on the AM4 test host. After a match, compare the relevant phase with the trusted run. Check `wall_ms`, `pause_ms` and `active_ms` together. Compare CPU jobs and expert copies to catch shifts between GPU and host work. Verification includes rows that get rolled back, so use the phase times for diagnosis and a fixed continuation for generation throughput.

The fixture samples a few shapes. Add a check that exercises the actual change. When every logit is identical, the corresponding next-token losses are identical too. Repeating the FP64 evaluation between speed experiments is unnecessary.

| What changed | Check before timing | Measure |
| --- | --- | --- |
| Projections or attention | Run `cargo run --locked --release --example tiles` or `cargo run --locked --release --example attention`. Include odd sizes and both sides of any dispatch boundary. | Fresh 4K and 16K prefill, time to first token and cooling |
| Grouped experts | Run `cargo run --locked --release -p moeon-core --example columns`. Check both sparse and dense inputs. | Time in the up and down projections and total prompt latency |
| Decode, speculative verification or cache | Run `cargo run --locked --release --example verify` and `cargo run --locked --release --example checkpoints`. Replay the same continuations. | Target and draft time per step, accepted tokens, single-client generation |
| Placement, transfers or scheduling | Run `MOEON_BATCH=4096 cargo run --locked --release --example workspace` and repeat with `MOEON_BATCH=16384`. Compare mixed CPU/GPU and GPU-only runs separately. | Expert copies, CPU jobs, waiting time, individual and eight-client rates |

For a promising result, alternate the trusted and candidate binaries on the same host. Use at least three rounds of identical work. Record every run, compare medians and ranges, and repeat if the apparent gain is within normal variation. Report wall time including cooling alongside any active-only rates. A thermal stop or incomplete request invalidates the run.

Before merging, [compare full captures](precision.md#comparing-captures) using `--exact`, check all affected draft and greedy decisions, and [compare live replies](performance.md#repeatable-http-measurements). Repeat the relevant tool, rewrite and concurrency tests. Keep the change only if accuracy is unchanged and the benefit survives end to end. A deliberate numerical correction requires a separate [FP64 evaluation](precision.md#accuracy-requirements) and [independent loss check](precision.md#loss-limit-for-numerical-corrections) before adopting a new baseline. The loss tolerance never applies to speed changes.

### Host and transfers

The CPU workers and GPU transfers both read experts from system memory. A staged expert costs 3.1875 MiB over PCIe. A CPU expert reads the up projection and only the active columns of the down projection. Reusing an expert in VRAM avoids both reads. Keep track of these costs separately.

1. **Measure the host.** Record physical cores available to the process, worker count, memory configuration and GPU link width and speed under load. [AM4 boards](https://www.amd.com/en/products/processors/chipsets/am4.html) span several PCIe generations. The 5700X measurements use PCIe 4.0 ×16. Treat slower links and smaller CPUs as separate benchmarks.
2. **Tune CPU work with transfers running.** Compare AVX2 worker counts with the same prompts, starting expert placement and GPU settings. Count copied pairs, CPU rows, process CPU time, cooling and wall time. Use fixed token sequences to check score and token changes before measuring live agents.
3. **Keep the host responsive.** Favor the smallest pool that sustains throughput across solo and concurrent requests. Check short tool replies as well as long prompts. Retain numeric overrides for different AM4 configurations. Keep instruction checks at runtime.

### GPU and application measurements

The [development targets](handoff.md#starting-point-for-v011) are median **5,000 prefill and 160 decode tok/s** at both prompt lengths, including cooling. For 4,096 and 16,360 fresh tokens the prefill budgets are 819.2 ms and 3.272 s. The [128-token replay](performance.md#http-replay-with-the-new-thermal-defaults) and the [longer cross-engine requests](performance.md#engine-comparison-on-am4) have different answers, draft acceptance rates and pacing. Compare each workload with its own baseline.

1. **Prefill.** Record time in dense projections, recurrence, sparse attention and expert processing separately. A [16,384-row batch](performance.md#am4-profile) holds both prompts in one pass on the test host. Compare permanent and borrowed expert slots after serving.
2. **Decode.** Use fixed continuations to separate target and draft costs. Compare useful tokens per verification pass, transferred expert pairs and CPU rows. Check both greedy tool calls and longer generated code.
3. **Concurrency.** Time eight synchronized streams from the first request to the last finish, including prefill. Record when every stream starts. Also run [two-agent workflows](agents.md#client-and-workflow-checks) and measure cached edits separately.

For layout changes, compare complete GPU-only logits, draft IDs and resumed checkpoints at identical batch geometry. Recheck mixed CPU/GPU output separately because placement can change reduction order. Include cooling in elapsed time and report it separately.

## Placement and CPU work

The [AM4 launcher](../examples/am4-xtx.sh) inherits options from the [AVX2 launcher](../examples/xtx-avx2.sh). These settings describe that combination. The raw server has [different defaults](setup.md#start-the-server).

| Work | AM4 behavior |
|---|---|
| [Resident weights](../crates/moeon-core/src/residency.rs) | The initial budget is 4,872 pairs across 28 routed layers. A [local histogram](performance.md#build-a-local-expert-profile) can seed placement. Recent routes influence promotion, with faster adaptation at six to eight clients. Conversation state can reclaim expert slots. |
| [Workspace reuse](../crates/moeon-core/src/engine/scratch.rs) | `MOEON_DECODE_CACHE=1` allows the engine to store extra expert pairs in idle prefill buffers. Check `workspace_experts` in `/stats`. When a busy batch needs no neural draft, the engine can also borrow space from draft weights and restore them before the next proposal. |
| [CPU assignment](../crates/moeon-core/src/engine/host.rs) | `MOEON_DECODE_CPU_SHARE=auto` adjusts for session count and misses. A fixed percentage is also supported. Both `MOEON_PREFILL_CPU_ROWS` and `MOEON_LONG_PREFILL_CPU_ROWS` default to 384 here. The latter applies to packed batches above 4K. |
| [AVX2 workers](../crates/moeon-core/src/engine/host/am4.rs) | The launcher sizes the pool for physical cores available to the process. It uses up to six workers for small jobs and eight for grouped work. The [host kernels](../crates/moeon-router/src/host.rs) use AVX2, FMA and F16C. |
| [Sparse expert projections](../crates/moeon-hip/kernels/columns.h) | `MOEON_SPARSE_EXPERTS=1` packs MXFP4 down projections by column. CPU and GPU vector paths can skip exact zeros. Larger groups use matrix instructions. |
| [Weight transfers](../crates/moeon-core/src/engine.rs) | The GGUF stays on disk while the packed expert weights occupy about 44.62 GiB of host RAM. One HIP stream stages missing weights while another computes. The CPU can compute selected misses in parallel. HIP events order the transfers. |

For a single route through a sparse expert, the GPU can copy the up projection and read only active down columns directly from pinned RAM. This applies to temporary slots and newly promoted experts with low usage scores. A second use of a promoted expert copies the missing down projection before the job runs. Multi-wave and tiled transfers still load complete pairs.

## GPU work and model precision

The [HIP kernels](../crates/moeon-hip/kernels) target gfx1100. Large batches use RDNA 3 wave matrix multiply-accumulate instructions (WMMA). Smaller batches use wave32 vector kernels.

| Operation | Implementation |
|---|---|
| Dense projections | [Scaled Q8](precision.md#scaled-q8-in-the-default-profile) applies to selected shapes in blocks 0–15 with at least 320 rows. Moeon (increased precision) uses [high and residual fragments](../crates/moeon-hip/kernels/panels.h) for large Q8 panels in blocks 0–19. The main and two correction products accumulate in FP32. |
| Short projections | Selected [Q8 vector kernels](../crates/moeon-hip/kernels/packed.h) use non-temporal loads for the weights while retaining ordinary loads for activations that many rows share. The [projection check](../examples/projections.rs) compares GDP, MQA and shared feed-forward outputs against individual FP32 dot products. The [stream check](../examples/streams.rs) covers the fused write and next read. |
| Grouped experts | Moeon uses one FP16 fragment per activation. In the first 20 blocks, Moeon (increased precision) also preserves activation residuals in [grouped up and down projections](../crates/moeon-hip/kernels/expert_tiles.h). |
| Routing | For tiled batches of at least 256 rows, the [router](../crates/moeon-hip/kernels/routing.h) stages losslessly stored BF16 gate weights and original activations in shared memory. Each workgroup scores 32 experts for 32 tokens in FP32. The fallback for FP32 weights uses a separate transpose and `gate8x12`. |
| Residual streams | [Fused updates](../crates/moeon-hip/kernels/streams.h) combine writes with the next layer’s reads. Eligible paths can also pack input directly for the next projection. |
| Sparse attention | The [index](../crates/moeon-core/src/engine/index.rs) selects up to 2,048 positions. [Tiled prefill](../crates/moeon-hip/kernels/mqa_tiles.h) shares packed keys across queries and accumulates four value columns at a time. Active KV pages store FP16 keys and values. The [long-context search](design.md#what-fits-where) can discard candidates using error bounds and verify the retained scores in FP32. For [mixed batches](performance.md#mixed-long-context-edits), check each conversation’s offsets, causal limit and retry path separately. |

## Coding agents

- [Sampled decoding](../crates/moeon-core/src/engine/shortlist.rs) can return the 64 control scores and up to 16,384 text scores within the sampler's cutoff. The CPU still applies the request's mask, sorting, probability calculations and random draw. If the list overflows or the draw needs an omitted score, the sampler reads the full row with the same random state. Mixed greedy and sampled batches, tool-name selection and reusable prompt scores keep the full rows.
- [Drafting and prompt lookup](agents.md#checking-speculative-output) let the target verify several tokens in one pass. [Source lookup](../crates/moeon-cache/src/lookup.rs) can recognize decoded and JSON-escaped file contents. Matches stop at source boundaries.
- [Prefix checkpoints](design.md#from-a-request-to-a-token) retain both recurrent state and attention pages. [KV spill](setup.md#keeping-older-live-kv-pages-in-ram) and storage for inactive checkpoints use separate RAM budgets.
- [Up to eight live sessions](agents.md#protocol) can share a pass. The scheduler can suspend long prompts between layers to advance another conversation.

## Verify on your workload

Use `GET /stats` before and after a run on an otherwise idle server. Subtract the starting values of `traffic.resident` and `traffic.routed` from their ending values. Divide the first difference by the second to get the fraction of routes served entirely from resident weights when the denominator is nonzero.

Several routes can share one transfer. `traffic.pairs_copied` counts complete pairs. `traffic.up_only_copied` and `traffic.down_only_copied` count individual projections. The top-level `expert_bytes` includes all three kinds of explicit copies. It excludes direct GPU reads from mapped RAM, activations and CPU reads. Use hardware counters to measure total PCIe traffic.

Use [the two-agent check](agents.md#client-and-workflow-checks) for tool correctness. Use [the streaming benchmark](performance.md#repeatable-http-measurements) for first-token latency and throughput. Different prompts and cooling settings can move both numbers.

For sustained throughput, run `python3 tools/replay.py --duration-s 600 --clients 8 --run 70639210 --require-cold` against a fresh server. Compare `sustained.combined_tps` across runs with the same `--run` ID. Record the [thermal thresholds](setup.md#thermal-management) from `gpu_pacing` and `cpu_pacing` in `/stats`, the starting temperatures and the increase in `thermal_pause_s`. The latter includes both CPU and GPU cooling.
