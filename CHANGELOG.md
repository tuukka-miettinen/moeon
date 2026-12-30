# Changelog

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
