# Scope and engineering plan

Optimize for time to a correct tool call and time to resume after a tool result. Use synthetic Pi and Hermes transcripts that include file reads, code edits, a test failure and a follow-up. Measure prompt processing, first visible token, generation, cache hits, total turn time and peak GPU temperatures separately. Include a second agent so throughput cannot hide a slow interactive turn.

The initial machine has one 24 GiB GPU and more model weights than VRAM. Keep common matrices on the GPU. Use host RAM for the remaining experts. Compare staged copies, direct CPU work and adaptive residency with the same model and token histories. A long prompt should have limited influence on expert placement for decoding.

## Workspace

| Crate | Responsibility |
| --- | --- |
| moeon-core | GGUF loading, Tekken tokenization and the NemoChonk graph |
| moeon-hip | HIP runtime bindings and native gfx1100 kernels |
| moeon-router | Expert selection and CPU vector math |
| moeon-cache | Exact prefix snapshots and tool block tokenization |
| moeon-serve | Pi and Hermes chat protocol |
| moeon-bench | Model checks, timing and machine-readable reports |

## Work to verify

- Compare per-layer outputs on real weights before enabling a faster kernel. For generation, check token choices from the same history and validate tool names, argument objects and final answers.
- Reuse state only at exact token boundaries. NemoChonk requires convolution and recurrent state alongside attention KV. Share complete immutable pages and isolate writes after a fork.
- Bound cache bytes and queue depth. Test simultaneous decodes, short follow-ups during prefill, priority, cancellation and streaming heartbeats.
- Try source-copy candidates from escaped tool output and numbered file listings. Verify every proposed token with the target model and the request's own constraints.
- Characterize performance with a fixed power cap and all available GPU temperature sensors. Preserve system cooling settings.

The design draws on experience with a tuned Pyroclast installation. The runtime and kernels are written independently. The scope is a single GPU, a single model family and a text API. There is no web UI or tool execution service.

## References

[Model architecture](https://github.com/mistral/Mistral5-NemoChonk-Preview) · [GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [Pi custom models](https://github.com/badlogic/pi-mono/blob/main/packages/coding-agent/docs/models.md)
