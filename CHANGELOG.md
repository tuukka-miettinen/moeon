# Changelog

## v0.4.1

- [NemoChonk](docs/performance.md#nemochonk-in-v041) returned the first token in a median of 157 ms for new short chats, down from 168 ms on v0.4.0. Follow-ups with test output took 182 ms, down from 197 ms. All 588 paired replies matched.
- [Short prompts](docs/optimizations.md#gpu-work-and-model-precision) can share Q8 projection work and reuse sparse expert weights across two tokens. Medium prompts can use the expert transfer buffer for projection panels without reserving more VRAM.
- [Score BetterBench runs](docs/performance.md#betterbench) with `python3 tools/score_betterbench.py PREFIX` to compare first-token latency, first-answer latency and decode speed. The scorer also reports prefill speed at four prompt depths.

## v0.4.0

- [Pi and other coding agents](docs/agents.md#nemochonk-tool-use-on-am4) can reuse more of a prompt after an edit. NemoChonk can also propose longer spans of tool arguments and verify them in one pass. With the tool changes alone, Pi completed three edits, four image reads and a recall question in a median of 4.79 seconds, down from 5.52.
- [NemoChonk on AM4](docs/performance.md#nemochonk-in-v040) sends fewer bytes per group during prefill. During decode, it overlaps transfers with shared expert work and reuses hidden states and attention addresses on the GPU. Median decode reached 166.5 tok/s at 4K and 161.1 tok/s at 16K on the RX 7900 XTX.
- [Windows 11 x64 support](README.md#windows-11) is experimental for NemoChonk and Qwen4. The performance tables use Linux.

## v0.3.0

- Serve [Qwen4 35B A3B](docs/qwen4.md) with `moeon --model qwen4` and the Unsloth UD-Q4_K_XL weights. This experimental backend handles one active request at a time. It supports the embedded draft head, prompt reuse, streamed replies, tool calls and image input with the BF16 projector. Clients use `qwen4-35b-a3b`.
- [NemoChonk](docs/optimizations.md) stores expert scales losslessly in a smaller format where possible. With the AM4 launcher, both tested MXFP4_MOE checkpoints save 896 MiB of pinned system RAM. Grouping GPU allocations and packing experts more tightly also leave more VRAM for conversation state and experts.
- Long NemoChonk prompts overlap expert transfers with work on weights already in VRAM. Short decode batches can compute routing scores and attention inputs together. Sparse routes can read only the active columns of a missing down projection on first use.
- Eligible sampled requests transfer fewer scores to the CPU. The CPU still applies the sampling rules and random draw, with full scores available for retries.

The default server remains NemoChonk Uncensored. [Build from source](docs/setup.md#build-and-verify) on Linux with a 24 GiB RX 7900 XTX. Download the [NemoChonk](docs/setup.md#get-the-model) or [Qwen4](docs/qwen4.md#build-and-weights) weights separately.

## v0.2.0

- Start the server with `moeon`. The default is Uncensored. Use `moeon --model nemochonk-original` for [original NemoChonk](docs/setup.md#original-nemochonk). Both checkpoints use the API model ID `nemochonk`.
- Start either checkpoint with [`moeon vibe`](docs/setup.md#vibe-coding-prompt) to add optional coding instructions. Existing `moeon serve` commands still work.
- [Image input](docs/setup.md#image-input) now fits screenshots from user and tool messages into 8,192 positions. Smaller images keep their normal resolution. Pi can continue a conversation after several large screenshots. Requests still have a 16-image limit and a 16 MiB JSON body limit.
- [Adaptive drafting for seeded sampling](docs/performance.md#adaptive-drafting-for-sampled-replies) improved single-client decode by 8.5% in the Rust and Python tests and 14.6% in a separate cached prompt comparison. Greedy generation and unseeded sampling keep their previous policies.
- Faster sparse attention and fused Q8 operations reduce GPU work. Use the [thermal controls](docs/setup.md#thermal-management) to set the GPU memory temperature target and check cooling time by sensor in `/stats`.

[Build from source](docs/setup.md#build-and-verify) on Linux with a 24 GiB RX 7900 XTX and a supported NemoChonk MXFP4_MOE checkpoint. [Download the weights separately](docs/setup.md#get-the-model).

## v0.1.0 · source preview

First preview for running [Pi and Hermes](docs/agents.md) on Linux with AM4, DDR4 and one 24 GiB RX 7900 XTX. The tested checkpoint is NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE. [Build from source and verify the two model shards](docs/setup.md). The preview provides source only. Download the weights separately.

### Serving

- Stream text and tool calls through the local chat completions endpoint. Up to eight simultaneous conversations can share prompt computation and reuse cached prefixes.
- [Long conversations](docs/design.md#what-fits-where) in a mixed batch can filter attention keys independently. Small edits can fetch selected KV rows from RAM without staging an entire layer.
- Use an optional Q8_0 MTP head for [adaptive speculative decoding](docs/agents.md#checking-speculative-output) on AM4. The target model verifies proposals. The client controls tool execution.
- Supply inline images with the optional BF16 projector. Extend the default 65,536 positions up to 1,048,576 and optionally [keep older live KV pages in RAM](docs/setup.md#keeping-older-live-kv-pages-in-ram).
- [Built-in thermal management](docs/setup.md#thermal-management) pauses and resumes inference automatically on AM4. Check the effective thresholds and cooling time in `/stats`. Hardware fan settings and power limits remain unchanged.

### Precision

- The default Moeon profile now applies Q8 scales after the dot product in selected projections of layers 0–15. The original default profile missed one decode KL check. The correction passed both modes on [12 independent texts](docs/precision.md#scaled-q8-in-the-default-profile).
- Select **Moeon (increased precision)** with `--prefill accurate` to retain more rounding residuals during prompt processing. Keep separate replay fixtures for each profile. The new default fixture ID is `fast-scaled-q8`.

### Limits

- Keep the unauthenticated server on loopback. GPU kernels target gfx1100. Other cards, models and quantizations have no release validation.
- A cold long prompt can take minutes. A retained prefix makes a small edit much faster. Server restarts, eviction or changes near the beginning can require a full replay.
- [HTTP measurements](docs/performance.md#http-replay-with-the-new-thermal-defaults) cover uncached and repeated prompts with the current defaults. Cooling can reduce sustained prefill throughput. Experimental [adaptive thermal pacing](docs/handoff.md#adaptive-thermal-pacing) adds checkpoints near the prefill limit and is off by default.
