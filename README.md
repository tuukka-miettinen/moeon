![moeon](docs/figures/moeon-angular.svg)

moeon is a Rust inference engine for coding agents. It runs [NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) locally on **AM4 systems with DDR4 and a Radeon RX 7900 XTX**.

**[v0.1.0 · source preview](CHANGELOG.md)** · [Setup](docs/setup.md) · [Pi and Hermes](docs/agents.md) · [How it works](docs/design.md) · [Measurements](docs/performance.md#v010-source-preview)

<a id="getting-started-for-ai-agents"></a>

## Quick start

You’ll need Linux x86-64, a dedicated 24 GiB RX 7900 XTX (gfx1100), at least 50 GiB of **available** host RAM, Rust 1.90+, HIP, Clang and LLD. Check the [CPU and sensor requirements](docs/setup.md#requirements) first.

[Download and verify the two Uncensored MXFP4_MOE shards](docs/setup.md#get-the-model). Start in the extracted source directory with just the text model. The first run needs no draft head, vision projector or expert profile.

```sh
export MOEON_MODEL="$HOME/models/nemochonk-mxfp4"
cargo build --release --locked
target/release/moeon devices --check
target/release/moeon inspect nemochonk
sh examples/am4-xtx.sh --port 8080
```

<a id="optional-multi-token-prediction"></a>

Keep the API on loopback because it has no authentication. Once the model loads, run this in another terminal. Look for version `0.1.0` in the health response and `4` in `choices[0].message.content`.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 2+2? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":16}'
```

Connect [Pi or Hermes](docs/agents.md) to `http://127.0.0.1:8080/v1` with model `nemochonk`. The default limit is 65,536 positions per conversation. Add the [optional Q8_0 draft head](docs/setup.md#optional-multi-token-prediction) for speculative decoding.

Try `python3 tools/demo.py` on an idle server for a [two-client tool call and cached edit](docs/agents.md#client-and-workflow-checks). The demo uses synthetic data and runs no model-generated commands. On a Ryzen 7 5700X with 96 GiB DDR4 and an RX 7900 XTX, one text-only run took 5.02 s to show the first text for a 16K log. After changing the last question, the server reused 16,128 tokens and showed the first text in 274 ms.

For screenshots, load the [BF16 vision projector](docs/setup.md#image-input). For long sessions, raise `--context` up to 1,048,576 positions and optionally [move older KV pages into RAM](docs/setup.md#keeping-older-live-kv-pages-in-ram).

<a id="precision-rule"></a>

## Accuracy first

**Fast prefill is the default.** v0.1.0 uses [scaled Q8](docs/precision.md#scaled-q8-in-fast-prefill) in selected early projections. For the more expensive arithmetic across the first 20 layers, run `sh examples/am4-xtx.sh --prefill accurate`. Both settings use the same checkpoint and KV cache format. A different prompt state can change the reply. See [choosing a prefill profile](docs/setup.md#choosing-a-prefill-profile).

Keep performance changes bit-exact **within each profile**. At fixed inputs, settings and expert placement, every FP32 logit, greedy choice and draft proposal must match the corresponding baseline. Run the [quick replay](docs/optimizations.md#between-optimizations) after each optimization.

Numerical corrections require at least **99% top-1 agreement** with FP64, mean KL at most **0.0005 nats** and a [paired loss check](docs/precision.md#loss-limit-for-numerical-corrections) for both prefill and decode. The original fast profile [missed a decode cross-check](docs/precision.md#results-on-30-texts). Scaled Q8 passed the [independent 12-text evaluation](docs/precision.md#scaled-q8-in-fast-prefill).

The [AM4 handoff](docs/handoff.md) covers earlier HTTP measurements, full-window checks and experiments to resume.

## License

[MIT](LICENSE) · [Pyroclast notice](third_party/Pyroclast-LICENSE) · [Separate model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
