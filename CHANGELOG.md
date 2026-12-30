# Changelog

## v0.1.0 · source preview

First preview for running [Pi and Hermes](docs/agents.md) on Linux with AM4, DDR4 and one 24 GiB RX 7900 XTX. The tested checkpoint is NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE. [Build from source and verify the two model shards](docs/setup.md). Weights and prebuilt binaries are separate from the source.

### Serving

- Stream text and tool calls through the local chat completions endpoint. Multiple conversations can share prompt computation and reuse cached prefixes.
- Use an optional Q8_0 MTP head for speculative decoding. The target model verifies proposals. The client controls tool execution.
- Supply inline images with the optional BF16 projector. Extend the default 65,536 positions up to 1,048,576 and optionally [keep older live KV pages in RAM](docs/setup.md#keeping-older-live-kv-pages-in-ram).
- [Built-in thermal management](docs/setup.md#thermal-management) pauses and resumes inference automatically on AM4. Check temperatures, fan speed and time spent cooling in `/stats`. Moeon leaves fan curves and power limits unchanged.

### Precision

- The default Moeon profile now applies Q8 scales after the dot product in selected projections of layers 0–15. The original default profile missed one decode KL check. The correction passed both modes on [12 independent texts](docs/precision.md#scaled-q8-in-the-default-profile).
- Select **Moeon (increased precision)** with `--prefill accurate` for the previous higher-precision prompt calculation. Keep separate replay fixtures for each profile. The new default fixture ID is `fast-scaled-q8`.

### Limits

- Keep the unauthenticated server on loopback. GPU kernels target gfx1100. Other cards, models and quantizations have no release validation.
- A cold long prompt can take minutes. A retained prefix makes a small edit much faster. Server restarts, eviction or changes near the beginning can require a full replay.
- [HTTP measurements](docs/performance.md#v010-source-preview) include both public defaults and a tuned configuration. Cooling reduced sustained prefill throughput at 4K and 16K. [Adaptive thermal pacing](docs/handoff.md#adaptive-thermal-pacing) is planned for v0.1.1.
