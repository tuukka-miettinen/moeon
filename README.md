![moeon](docs/figures/moeon-angular.svg)

moeon is a Rust inference engine for coding agents. It runs [NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) locally on **AM4 systems with DDR4 and a Radeon RX 7900 XTX**.

**v0.1.0 · source preview** · [Setup](docs/setup.md) · [Pi and Hermes](docs/agents.md) · [How it works](docs/design.md) · [Benchmarks](docs/performance.md#accuracy-and-speed-on-am4)

<a id="getting-started-for-ai-agents"></a>

## Quick start

You’ll need Linux x86-64, a dedicated 24 GiB RX 7900 XTX, at least 50 GiB of available host RAM, Rust 1.90+, HIP, Clang and LLD. Check the [requirements](docs/setup.md#requirements) first.

Put the two **Uncensored MXFP4_MOE** GGUF shards in their own directory. Run these commands from the repository root.

```sh
export MOEON_MODEL=/path/to/nemochonk
cargo build --release --locked
target/release/moeon devices --check
target/release/moeon inspect nemochonk
sh examples/am4-xtx.sh --port 8080
```

<a id="optional-multi-token-prediction"></a>

Connect to `http://127.0.0.1:8080/v1` with model `nemochonk`. Keep the API on loopback because it has no authentication. See the setup guide for a [test request](docs/setup.md#start-the-server), the [optional draft head](docs/setup.md#optional-multi-token-prediction) and [cooling for long prompts](docs/setup.md#troubleshooting).

For screenshots, load the [BF16 vision projector](docs/setup.md#image-input). For long sessions, raise `--context` up to 1,048,576 positions and optionally [move older KV pages into RAM](docs/setup.md#keeping-older-live-kv-pages-in-ram).

<a id="precision-rule"></a>

## Accuracy first

**Fast prefill is the default.** To use the previous, higher-precision prompt calculation, run `sh examples/am4-xtx.sh --prefill accurate`. Both settings use the same checkpoint and KV cache format. A different prompt state can change the reply. See [choosing a prefill profile](docs/setup.md#choosing-a-prefill-profile).

Keep performance changes bit-exact **within each profile**. At fixed inputs, settings and expert placement, every FP32 logit, greedy choice and draft proposal must match the corresponding baseline. Run the [quick replay](docs/optimizations.md#between-optimizations) after each optimization.

Numerical corrections require at least **99% top-1 agreement** with FP64, mean KL at most **0.0005 nats** and a [paired loss check](docs/precision.md#loss-limit-for-numerical-corrections) for both prefill and decode. [See the results on 30 texts](docs/precision.md#results-on-30-texts).

The [AM4 handoff](docs/handoff.md) includes the latest HTTP measurements, full-window checks and experiments to resume.

## License

[MIT](LICENSE). Model weights have separate licenses.
