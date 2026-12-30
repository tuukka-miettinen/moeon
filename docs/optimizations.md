# Which optimizations does moeon use?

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

The [timed replay](precision.md#quick-check-for-performance-changes) takes about 39 seconds including model load on the AM4 test host. The original fixture still works. After a match, compare the relevant phase with the trusted run. Check `wall_ms`, `pause_ms` and `active_ms` together. Compare CPU jobs and expert copies to catch shifts between GPU and host work. Verification includes rows that get rolled back, so use the phase times for diagnosis and a fixed continuation for generation throughput.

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

Measure time to first token, generation and eight-client throughput separately. The [historical comparison](performance.md#comparing-the-previous-engine) gives targets of 0.963 s at 4K, 3.327 s at 16K, about 156 generated tokens/s and 283 tokens/s across eight clients. The servers used different settings. Judge each change against a saved moeon binary on the same host.

To exceed 5,000 prefill tokens/s, a fresh 4,096-token prompt must finish in under 819.2 ms and 16,360 tokens in under 3.272 s. On the [corrected 4K replay](performance.md#accuracy-and-speed-on-am4), active prefill alone would need to save about 733 ms. The [4K profile](performance.md#where-prefill-time-went) identifies the [compensated panel](precision.md#what-changed-in-the-standard-build) products as the largest cost. Test how many rows a GPU wave handles while retaining the same 256-product partial sums, correction order and final rounding. The four GDP projections consume the same input stripe. Measure whether sharing its packed representation helps while keeping the high and residual fragments intact. Packing alone accounts for only a small fraction of the time needed to reach that rate. Profile attention and grouped experts separately. Reuse packed inputs only while all of their high and low fragments remain live. Verify the total with cooling included.

1. **Fit long prompts.** Keep one routing decision per layer across 16,360 tokens. Reuse temporary storage between projections and bound the number of simultaneous rows. Check free VRAM after load and permanent and borrowed expert slots after serving. Aim for a 16,384-row batch with at least 174 configured experts per routed layer on average.
2. **Reduce prefill time.** Profile dense projections, the recurrence, sparse attention and expert processing separately. Test changes first on fixed rows, then measure fresh 4K and 16K requests. Record transfer counts and CPU work to distinguish computation from waiting for weights.
3. **Reduce decode time.** Replay fixed continuations to separate target and draft costs. Compare useful tokens per verification pass, transferred expert pairs and CPU rows. Measure any draft changes with full target verification and include tool and edit workloads.
4. **Check concurrency.** Compare eight synchronized streams including prefill, time until all streams start, and one-, two- and four-agent workflows. Tune batching only if queueing or partial batches account for a measurable delay.

For layout changes, compare complete GPU-only logits, draft IDs and resumed checkpoints at identical batch geometry. Recheck mixed CPU/GPU output separately because placement can change the reduction order. Repeat the HTTP tests with the same model, profile, context, prompt markers, temperature limits and idle intervals. Include cooling in wall time and report it separately. Keep the existing launch defaults until the overall workload benefits.

## Placement and CPU work

| Technique | Current behavior |
| --- | --- |
| Dynamic expert caching in VRAM | [Active](../crates/moeon-core/src/residency.rs). Each layer scores recent routes, promotes useful experts and protects active slots. A local `.eprof` histogram distributes the permanent budget across 28 routed layers by frequency. A double-buffered 128-pair staging ring frees about 717 MiB compared with full-layer staging. The [AM4 launcher](../examples/am4-xtx.sh) starts with 4,872 permanent slots at `--hot 174`. Conversation state can [borrow and return memory](performance.md#making-room-for-conversation-history). The AM4 profile [gives recent routes more weight with six to eight clients](performance.md#expert-placement-with-six-to-eight-clients). |
| Reusing prefill buffers | [Optional](performance.md#using-idle-prefill-memory-for-decoding). With `MOEON_DECODE_CACHE=1`, the [compact workspace](performance.md#sharing-scratch-space-across-a-16k-prompt) can cache 336 extra expert pairs during decode at a 4K batch limit. Up to 273 survive a tool reply of 256 rows or less. At a 16K batch limit the corresponding capacities are 538 during decode and 201 through 4K rows. See `workspace_experts` in `/stats` for current capacity. |
| Reusing idle draft weights | With the same option and MTP loaded, [busy batches](performance.md#lending-draft-memory-to-the-target) can borrow another 512 slots. The server starts a loan with at least six active lanes, no suspended work and no lane requesting a neural draft. It restores the weights before the next neural proposal. |
| Expert prewarming | [Optional](performance.md#build-a-local-expert-profile). Set `MOEON_EXPERT_PROFILE` to a local histogram. Placement continues to adapt. |
| Loading sparse experts | [Parallel packing](performance.md#loading-expert-banks-on-am4) uses up to four CPU helpers while the engine pins the next layer's host memory. Quiet mode and configurations with fewer than two CPU workers load serially. |
| Parallel CPU and GPU experts | [Optional](performance.md#keeping-some-routes-on-the-cpu). Try `MOEON_CPU_WORKERS=4` and `MOEON_CPU_SHARE=35`. The GPU runs shared and resident work while the CPU computes selected misses. With up to eight input tokens, the GPU [reads CPU results directly](performance.md#reading-short-cpu-expert-results-directly). |
| Asynchronous PCIe transfers | [Active](performance.md#computing-while-weights-move). One HIP stream stages missing weights while another computes. Some layers still have to wait. |
| Small transfers during generation | [One upload per pass](performance.md#batching-small-transfers-during-generation) carries the page list, sequence descriptors, row indices and token IDs. The GPU returns greedy scores and draft candidates through mapped host memory. |
| Adaptive workload balancing | Partial. The planner changes its assignment based on misses, batch size, repeated routes and the CPU budget. Try [`MOEON_DECODE_CPU_SHARE=auto`](performance.md#automatic-placement-for-one-or-more-agents) to adjust the CPU share with the number of sessions and misses. A fixed percentage such as `50` also works. For [tool replies](performance.md#short-additions-to-tool-conversations) and [longer inputs](performance.md#sharing-prefill-across-the-5700x-and-7900-xtx), the AM4 profile sets `MOEON_PREFILL_CPU_ROWS=384`. [Batches above 4K](performance.md#cpu-experts-above-4k) use `MOEON_LONG_PREFILL_CPU_ROWS`, which inherits that value in the AM4 launcher. |
| AVX2 and AVX-512 | The Ryzen 7 5700X uses [AVX2, FMA and F16C](../crates/moeon-router/src/host.rs). The row kernel [processes two or four blocks at a time](performance.md#keeping-avx2-sums-in-registers). The [AM4 profile](performance.md#am4-profile) uses up to six workers for small jobs and up to eight for large groups. It counts physical cores available to the process. Numeric worker settings keep a fixed pool. There is no AVX-512 implementation. |
| Activation sparsity | [Optional](performance.md#sharing-sparse-expert-weights-between-the-cpu-and-gpu). `MOEON_SPARSE_EXPERTS=1` packs MXFP4 down projections by column. The AVX2 and HIP vector paths skip exact zeros. In matrix batches [four waves](performance.md#four-waves-for-column-packed-experts) share each 128-row stripe and keep the WMMA calculation. Early blocks use a second accumulator for the residuals. |
| SSD expert offload | Unsupported. The GGUF lives on disk. Its 44.62 GiB of expert weights stay in host RAM during inference. |

## GPU work and model precision

| Technique | Current behavior |
| --- | --- |
| RDNA 3 kernels | [Native HIP kernels](../crates/moeon-hip/kernels) target gfx1100 with wave32 for the RX 7900 XTX. |
| GPU matrix instructions | [WMMA](../crates/moeon-hip/kernels/tiles.h) accelerates larger groups. Small batches use wave-level vector kernels. |
| Large Q8 projections | Moeon uses [scaled Q8](precision.md#scaled-q8-in-the-default-profile) for selected projections in blocks 0 to 15. Moeon (increased precision) keeps two FP16 fragments per operand in [blocks 0 to 19](precision.md#what-changed-in-the-standard-build) for large Q8_0 panels. The GPU computes the main product and two residual products with FP32 accumulators. Later blocks use one fragment per operand. |
| Grouped experts | Moeon uses one FP16 fragment per activation. In the first 20 blocks, Moeon (increased precision) preserves the rounding residuals in [grouped up and down projections](../crates/moeon-hip/kernels/expert_tiles.h). Two FP16 fragments fit in the original FP32 workspace. SIMD and small-batch expert paths keep their existing reduction order. |
| Narrow Q8 projections | At 1,024 prompt rows and above, [GDP and MQA projections](performance.md#narrow-q8-projections-during-prefill) reuse a weight packet across 12 tokens and each activation across three or four outputs. |
| Expert routing | For at least 256 prompt rows the [FP32 router](performance.md#scoring-eight-experts-per-wave) scores eight experts for twelve tokens per wave. It preserves the accumulation order and the ten selected routes. |
| Register pressure | Kernel tuning includes inspection of register allocation and scratch memory in the compiled device code. Resource use depends on the shape and compiler. |
| Memory tiling and reuse | [Dense panels](../crates/moeon-hip/kernels/panels.h), [gathered expert inputs](performance.md#gathering-expert-inputs-once) and [shared weight reads](../crates/moeon-hip/kernels/vector.h) reduce repeated loads. |
| Expert groups | Both [MXFP4 projections](performance.md#sharing-mxfp4-packets-across-expert-groups) reuse decoded weights for two full groups of 64 rows from the same expert. |
| Residual streams | [Large prompts](performance.md#sharing-residual-reads-during-prefill) share a read between attention and routing. Where the single-fragment panel path applies, the attention update also builds the next feed-forward input in its final memory layout. |
| Mixed precision | [Supported layout](../crates/moeon-core/src/gguf.rs) uses MXFP4 experts, Q8_0 dense matrices and floating-point routing. GSQ-RCO IQ3_S is planned. IQ2 is unsupported. |
| Sparse attention | [Active](performance.md#reusing-sparse-attention-reads). The index selects up to 2,048 positions. Short batches fuse `q`, `k`, `v`, index key and index projection (`mqa_proj1..8`/`mqa_kv1..8`). Large prefill stripes [pack queries once](performance.md#packing-attention-queries-during-prefill) and reuse them across two key tiles. Prefill also uses four-column value accumulation (`mqa_sum4`) and, in the later blocks, shared packed GDP activations (`panel_x`). Several query heads [share each cache read](performance.md#sharing-key-and-value-reads-across-attention-heads). The [recurrent blocks](performance.md#two-recurrent-state-rows-per-wave) keep their own state. |
| CPU/GPU synchronization | [The compute stream](performance.md#dispatching-experts-on-the-compute-stream) reads the expert assignments directly. HIP events order the larger weight transfers. `MOEON_BLOCKING_SYNC=1` lets the CPU yield during waits. The host still participates in layer scheduling. |

## Coding agents

| Technique | Current behavior |
| --- | --- |
| Multi-token prediction | [Optional Q8_0 prediction head](performance.md#neural-proposals). With `MOEON_MTP_ADAPTIVE=1`, confidence can vary proposal depth for a single greedy stream. The target model verifies proposals. |
| Prompt lookup | [Enabled for eligible requests](performance.md#verified-copies). Matches can come from the prompt or recent output. [Tool argument drafts](performance.md#drafting-tool-arguments-across-coding-sessions) can reuse an earlier call or the first required field with `MOEON_TOOL_DRAFT=1`. Use `"moeon_lookup": false` to disable it for a request. |
| Repeated source code | [Included in lookup](../crates/moeon-cache/src/lookup.rs). The engine can use decoded contents and [JSON-escaped file text](performance.md#rewriting-a-file-through-a-tool) when proposing a continuation. A match cannot cross a source boundary. |
| Prefix reuse | [Active](performance.md#checkpoints-inside-prefill). The cache matches exact token prefixes and checkpoints both recurrent state and attention pages. |
| KV cache quantization | Active attention pages store [FP16 keys and values](../crates/moeon-hip/kernels/attention.h). During [tiled prefill](../crates/moeon-hip/kernels/mqa_tiles.h), only the fresh rows retain temporary key and value residuals. The sparse index can still use the normalized FP32 keys for these rows. There is no integer KV quantization. |
| KV offload to host RAM | [Live KV streaming](setup.md#keeping-older-live-kv-pages-in-ram) uses `--kv-spill` for older blocks in active conversations. `MOEON_HOST_CACHE_MIB` separately enables [storage of inactive checkpoints](performance.md#switching-between-conversations). |
| Concurrent requests | [Up to eight live sessions](agents.md#protocol) can share a pass. The scheduler can suspend long prompt processing between layers to advance another conversation. |

## Verify on your workload

Use `GET /stats` before and after a run on an otherwise idle server. Subtract the starting values of `traffic.resident` and `traffic.routed` from their ending values. Divide the first difference by the second to get the resident fraction when the denominator is nonzero. A repeated route can reuse the same transfer within a pass. Consequently `traffic.pairs_copied` counts transferred expert pairs and can be much smaller than the number of missed routes.

Use [the two-agent check](agents.md#two-clients-using-normal-gpu-pacing) for tool correctness. Use [the streaming benchmark](performance.md#repeatable-http-measurements) for first-token latency and throughput. Different prompts and cooling settings can move both numbers.

For sustained throughput, run `python3 tools/replay.py --duration-s 600 --clients 8 --run 70639210 --require-cold` against a fresh server. Compare `sustained.combined_tps` across runs with the same `--run` ID. Record the [CPU thresholds](performance.md#cpu-pacing-with-the-standard-gpu-settings) from the `cpu_pacing` field in `/stats`, the starting temperatures and the increase in `thermal_pause_s`. The latter includes both CPU and GPU cooling.
