# How Moeon serves coding agents

Moeon runs one model on one AMD GPU. Pi or Hermes owns the tools, checks the arguments and decides whether to execute them. The server reads a chat transcript and returns text or a function call. Its most important latency measurements are the time until a usable call and the time to resume after a tool returns.

## Workspace

| Crate | Responsibility |
| --- | --- |
| moeon-core | GGUF loading, Tekken tokenization and the NemoChonk graph |
| moeon-hip | HIP runtime bindings and native gfx1100 kernels |
| moeon-router | Expert selection and CPU vector math |
| moeon-cache | Exact prefix snapshots and tool block tokenization |
| moeon-serve | Pi and Hermes chat protocol |
| moeon-bench | Model checks, timing and machine-readable reports |

## From a request to a token

1. **Render the transcript.** The server formats the messages and function definitions for NemoChonk. A bounded cache reuses tokenized text blocks, always matching their exact bytes. Model control tokens stay separate. Request permits cover tokenization and execution. A disconnected stream releases its place in the queue.
2. **Restore an exact prefix.** The scheduler finds the longest usable token match. A checkpoint holds the convolution history and recurrent state alongside its attention pages. A hit covering the entire prompt also needs the next-token scores. Separate conversations can share immutable pages. An append to a shared page makes a private copy. If repeated edits split a long prompt before its final page, a partial match can suggest where to save another checkpoint during prefill. Reusing the checkpoint still requires an exact match.
3. **Pack independent work.** One worker owns the HIP device. It combines prefill and decode work from live conversations. Requests with the same prefix, priority and expert policy can evaluate their common extension once. The worker checks image identities too. It can share a long prefix up to the first checkpoint only a follower needs. Each branch gets a private copy of the recurrent state. A long prefill can yield between layers. For a very long index search, it can also yield after a group of query rows. The worker preserves completed selections, packed search inputs, residual streams and pending rollback records while short conversations advance.
4. **Route by token.** On each routed layer, the GPU evaluates the original floating-point gate and selects ten of 512 experts per token. The device starts attention and the shared feed-forward work while a second stream stages missing weights. During [mixed prefill](optimizations.md#placement-and-cpu-work), CPU and GPU experts can run concurrently. The GPU worker joins the CPU work before merging its results. The planner groups repeated experts but records each route's original output position. Reduction follows routing order.
5. **Choose and verify.** Source lookup can propose pieces of a file or tool result. The optional MTP layer can propose tokens when lookup has no match. The target model verifies proposals with the request's sampler and token constraints. On disagreement, the engine keeps the verified input prefix and uses the target's choice for the next step. No proposal can call a tool on its own.
6. **Stream the result.** A bounded channel keeps a stalled client from blocking other agents. The server sends a finish reason and timing fields. Streaming clients request token counts with `stream_options.include_usage`. A tool response can reuse the resulting history on the next turn.

## Image prompts

The optional [BF16 projector](setup.md#image-input) uses the NemoChonk Pixtral encoder. The server decodes inline images on the CPU, applies their orientation and resizes them on a 28-pixel grid. On the GPU, 30 encoder layers attend over 14 × 14 patches. Four adjacent patches become one 3,072-element embedding. A learned embedding separates rows. The target receives these vectors in all three residual streams. The draft uses ordinary image placeholder IDs.

When several small pictures arrive in one request, they can share the transfer of each encoder layer’s weights. Each picture uses its own attention window and patch coordinates. The server compares compressed image bytes before reusing a projection. Each distinct entry gets a fresh identifier in the prefix key. That identifier never reaches the sampler or the embedding lookup. A packed prefill copies only the intersection of each image with its current chunk, including when a checkpoint falls inside a picture.

## Which experts run

[![Three measured sets of ten activated experts in block 3](figures/routing.svg)](results/first-layer.json)

Each panel shows the 512 experts in block 3 for one input token. The ten orange squares mark the experts selected for that token. Run `python3 tools/routing_art.py` to recreate the plot from the [recorded routes](results/first-layer.json).

## What fits where

The initial 49.72 GiB Uncensored MXFP4_MOE checkpoint is larger than the 24 GiB GPU. Moeon keeps the packed experts in host memory. The [AM4 launcher](setup.md#start-the-server) budgets an average of 174 expert pairs per routed layer, or 4,872 across 28 layers. The raw `serve` command defaults to 144 per layer. A local histogram can distribute slots unevenly and seed the cache, which continues to adapt to the live workload. The router caps the contribution of a long prompt to keep it from dominating decode placement. Under memory pressure, the runtime can release expert slots for conversation state. With [workspace reuse](optimizations.md#placement-and-cpu-work) enabled, the engine also keeps experts in idle prefill buffers between small batches.

The main arithmetic paths are WMMA matrix tiles for groups of similar inputs and wave32 vector kernels for small batches. Both run on gfx1100. CPU assistance uses AVX2, FMA and F16C for selected cold routes. It is optional. Different accumulation orders can change a generation, so test seeded samples and exact tool arguments as well as throughput. For explicitly seeded non-greedy requests the worker keeps expert computation on the GPU and restricts prefix reuse accordingly.

The engine selects its [prefill profile](setup.md#choosing-a-prefill-profile) once at startup. In the default Moeon profile, selected large projections in the first 16 layers multiply exact Q8 levels by two activation fragments before applying each group scale in FP32. In Moeon (increased precision), large Q8 panels and grouped expert tiles retain additional residuals through the first 20 layers. Both use the same single-token decode kernels. The [precision checks](precision.md#scaled-q8-in-the-default-profile) measure how the prompt state affects later predictions.

Three budgets determine how long a conversation stays available.

- `--cache-mib` limits retained prefixes, including shared pages already spilled to RAM. It counts shared allocations once. The AM4 launcher sets 512 MiB. A [full-window edit](setup.md#retaining-a-million-token-conversation) needs much more.
- `MOEON_HOST_CACHE_MIB` can add storage for inactive checkpoints in system RAM.
- `--kv-spill` limits the pinned RAM used by older **live** KV pages across all slots. `--kv-window` sets the minimum recent GPU history per conversation, in blocks of 4,096 tokens.

Each cache tracks the longest shorter checkpoint that matches every token up to that point. When choosing an entry to evict, it weighs the number of positions that would need recomputation along with recency and hit count. For example, four answers to the same 16K prompt can each fall back to that prompt. Evicting a different conversation's only checkpoint may cost its entire history.

For active conversations, [KV streaming](setup.md#keeping-older-live-kv-pages-in-ram) moves sealed blocks into registered host memory. The newest pages remain writable in VRAM. A prefill can reuse two temporary GPU allocations across all eight attention layers. The scheduler restores the original page pointers before running the draft or interrupting the pass. Run `cargo run --locked --release --example spill` with `MOEON_MODEL` and `MOEON_MTP` to compare scores, proposals, rollback and restores with the resident path.

The target and draft search the same page layout. An optional parallel page table points to the GPU copies of the 128 index columns. Zero entries use the original 640-column rows. During decode, the model can reuse the score buffer to gather up to 2,048 selected key/value pairs per query and share them across its 16 heads. Each query keeps its own causal limit.

Long prompts pack historical index keys at the cache precision and keep the new keys in FP32. The [exact selector](../crates/moeon-hip/kernels/index.h) finds the 2,048th score one byte at a time. It emits higher scores first and fills the remaining slots with ties. Within each set, the original kernel visits positions by lane, then by step within the lane. Preserving that order also preserves the accumulation order in attention.

One workgroup can keep up to 131,072 scores in registers. For a longer row, eight workgroups each select 2,048 positions from 32 consecutive lanes. A second kernel merges these lists in lane order. A discarded position already has 2,048 positions in its own group that either beat it or tie it and come earlier. The merge therefore reproduces the same result even when every score is equal. The temporary lists use 64 KiB per query from the existing score buffer. If the buffer can hold only the scores, selection falls back to one workgroup that rereads them. The [index check](../examples/index.rs) covers mixed causal lengths, cutoff ties and a million-position row.

For each conversation with at least 196,608 visible positions, 8,192 prior positions and 128 new rows, [the long-context search](../crates/moeon-core/src/engine/screen.rs) can rule out keys before computing every FP32 score. The GPU reuses scratch space across conversations. Each conversation keeps its own selected positions. Any search that cannot fit a stripe and its retry buffers falls back to full scoring.

In mixed batches with long histories, adjacent queries can share index keys within one conversation. The scorer clips each group to the conversation and the available scratch space. Retries use the original row descriptors. For eligible small edits, the GPU gathers selected KV rows from RAM. A new chat in the same batch still uses its own dense, causal history.

1. For each query and key, reconstruct a vector from signed bytes and one FP32 scale. Keep upper bounds on the vector norms and the measured reconstruction errors. An integer dot product of 128 signed levels with magnitude at most 127 fits exactly in FP32.
2. With original vectors `q, k` and reconstructions `Q, K`, the absolute dot product error is at most `‖q‖ ‖k−K‖ + ‖q−Q‖ ‖K‖`. Clamping at zero cannot increase this error. Add the four bounds weighted by the absolute gate values. The [GPU kernels](../crates/moeon-hip/kernels/screen.h) check the inflated norms, add a rounding allowance of `2^-15 ‖q‖ ‖K‖` per head and include a positive floor for underflow. Invalid inputs or a failed norm check disable filtering.
3. An 8,192-key sample suggests a cutoff. Each causal key whose upper bound reaches that cutoff stays in the candidate list. Score these keys again with the original FP32 operations in the original reduction order. Keep the result only when the exact 2,048th score strictly exceeds the cutoff. This includes every possible tie. Fewer than 2,048 or more than 32,768 candidates also force a full search of that row.

The [index test](../examples/index/screen.rs) checks the omitted keys individually against the original scores. It also checks final ordered positions for conversations starting partway through a batch, partial stripes, equal scores, negative gates, out-of-range values and a deliberately undersized candidate set.

Run `cargo run --locked --release --example interrupt -- --long` with `MOEON_MODEL` and `MOEON_MTP` to check a 16,384-token append to a 196,608-token history while a second conversation decodes between search stripes.

## Temperature monitoring

The [monitor](../crates/moeon-core/src/thermal.rs) samples GPU sensors and fan speed. The AM4 launcher also enables the Ryzen CPU sensor. During large prefills, alternating fences bound the work queued between checks while the fans run. Small batches can overlap sensor reads with GPU work. When a sensor reaches its pause threshold, the server waits for queued work to finish and checks all temperatures before resuming. See [settings and stop conditions](setup.md#thermal-management).

Optional [adaptive pacing](handoff.md#adaptive-thermal-pacing) inserts extra fences after long expert and attention kernels as the hotspot approaches its limit or the fans start. Each fence gives the monitor another opportunity to take a reading when one is due. The sampling interval, pause thresholds, resume conditions and emergency stops stay unchanged.

## How to verify a change

- Run `cargo test --workspace --locked` for the CPU tests. Test changed kernels on the GPU against their reference implementations with uneven shapes and partial groups.
- Run the [real-model smoke test](setup.md#build-and-verify) before starting a server. Measure fresh, cached and interleaved calls separately.
- Use [the agent checks](agents.md#client-and-workflow-checks) to validate function names, structured arguments and final answers. A repeated output hash measures text agreement. A tool test checks that the result works.
- Report input and output lengths, CPU settings, draft configuration, the number of simultaneous clients, cooling pauses and peak temperatures with the [benchmarks](performance.md). Keep the power and fan settings unchanged between runs.

The image processor adapts the [MIT Pyroclast](../third_party/Pyroclast-LICENSE) preprocessing and projector layout to the Moeon HIP backend. The scope stays focused on single-GPU inference for text and image inputs. There is no web UI, tool execution service or multi-GPU scheduler.

## References

[Model architecture](https://github.com/mistral/Mistral5-NemoChonk-Preview) · [GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [RDNA 3 matrix instructions](https://gpuopen.com/learn/wmma_on_rdna3/) · [Pi custom models](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md) · [Hermes providers](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/content/en/integrations/providers.md)
