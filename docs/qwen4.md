# Qwen4 35B A3B on an RX 7900 XTX

Start one local server with `moeon --model qwen4`. The client model ID is `qwen4-35b-a3b`. This experimental backend handles one active request at a time. It needs the GPU to itself. Stop other inference processes before starting it. The commands below target Linux. For PowerShell, see [Windows 11 setup and limitations](../README.md#windows-11).

## Build and weights

Follow the [build instructions](setup.md), or build into a separate directory to leave another installation intact.

```bash
cargo build --release --locked --target-dir target/qwen4
bin=target/qwen4/release/moeon
model="$HOME/opt/models/Qwen4-35B-A3B-GGUF"
```

The tested [Unsloth revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad) has two UD-Q4_K_XL shards totaling 33.75 GiB, including the draft layer. The optional BF16 image projector adds 861 MiB. Different conversions with similar names may have different tensor types. Skip the download if the files are already installed.

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
  --include 'UD-Q4_K_XL/*.gguf' 'mmproj-BF16.gguf' --local-dir "$model"
(cd "$model" && sha256sum --check -) < docs/qwen4.sha256
```

Moeon searches `~/opt/models` and `~/models` for `Qwen4-35B-A3B-GGUF/UD-Q4_K_XL`. To override discovery, set `MOEON_MODEL` or pass `--model-dir` pointing to the shard directory or a shard. For vision, put `mmproj-BF16.gguf` in the shard directory or its parent named `Qwen4-35B-A3B-GGUF`, or specify `--mmproj FILE`.

```bash
"$bin" inspect qwen4
"$bin" run qwen4 -p 'Respond only with the result of 12+30.' -n 16
"$bin" --model qwen4
```

## Use the server

In another terminal, try a chat request. The server binds to loopback by default.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a Rust function for merging two sorted lists."}],"temperature":0.6,"top_k":20,"top_p":0.95,"max_tokens":512}'
```

- Use the OpenAI chat completions protocol with `/v1` as the base URL. `GET /health` reports the backend, context, vision and draft settings. `GET /v1/models` reports the client model ID.
- Streaming, seeded sampling, stop strings and function tools are available. Send tool results as `role: "tool"` with the original call ID. The client runs the function. A valid tool call must have both model control tokens and the name of an offered function. Treat model arguments as untrusted input.
- Reasoning defaults to `off`. Set `reasoning_effort` to `low`, `high` or `xhigh`. The server maps `medium` to `high` and returns thinking in `reasoning_content`. The CLI uses high effort with `--think`. For the checkpoint semantics, see the [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- Send still images as base64 data URLs using `image_url` parts. Up to 16 PNG, JPEG or WebP images share 8,192 visual tokens. Larger inputs are resized, with a 4,096-token limit per image. The vision server limits HTTP bodies to 16 MiB. Remote URLs, video and file paths are unsupported.
- The server defaults to `--context 65536` and `--slots 1`. Larger contexts use more VRAM and can move some experts to RAM. A long prompt must leave room for both model state and temporary buffers. The maximum in checkpoint metadata is not a tested hardware limit.
- Repeating the last prompt or extending a conversation can reuse its state. The cache checks token IDs and resized image pixels. Check `usage.prompt_tokens_details.cached_tokens` for hits. Use `--cache-mib 0` to disable conversation reuse. This backend retains one prompt snapshot when the budget is at least 70 MiB.
- Use `--no-mtp` to turn off drafting. Use `--reference` for the slower [text-only CPU path](flash.md), optionally with `--gpu --hot N` for mixed placement. Setting a positive `--hot` also selects that path. The native backend manages expert placement automatically.
- Use text responses with `n=1`. The server does not enforce JSON schemas or provide the NemoChonk-only Vibe prompt, multi-slot scheduling or disk-backed caches.

## Implementation

The [Rust runtime](../crates/moeon-core/src/flash/qwen4) handles model validation, weight packing, memory placement, prompt processing and generation. Its [HIP kernels](../crates/moeon-hip/kernels/qwen4) adapt RDNA kernels from [Pyroclast](https://github.com/AlienTekOrigin/Pyroclast/tree/f5d0c5663f2ad0fa35d6c9a7e99d0c04f4c586a5) under the [MIT notice](../third_party/Pyroclast-LICENSE). No Pyroclast installation is required.

The 40-layer trunk routes each token to 8 of 256 experts per layer. Q4_K, Q5_K and Q6_K expert weights keep their original bit widths and scales. Different layers use different slot sizes. The n-gram table and a backup of the movable experts stay in page-locked RAM. Allow roughly 23 GiB for these host allocations plus overhead, file cache and the rest of the system. The model loads from disk at startup. Inference uses VRAM and RAM.

The device groups prompt tokens by expert. While a layer computes attention, a second stream can transfer its nonresident experts. After prefill, the runtime returns temporary space to the experts. During speculative decoding it stores a single large FP32 recurrent state plus the per-token corrections needed to commit any accepted prefix. Each guess from the draft layer or a matching text span goes through the target model and the request's sampler.

The fast path uses FP16 prompt intermediates and KV, FP32 accumulation and FP32 recurrent state. The reference path uses different arithmetic. Small rounding differences can change expert routing and generated text.

On an idle card, check serial and batched scores, cached retries, filtered scores, and draft versus ordinary generation with the actual checkpoint.

```bash
MOEON_QWEN4_MODEL="$model/UD-Q4_K_XL" \
  cargo test --release --locked -p moeon-core --lib qwen4_target_scores_cache_and_drafting -- --ignored
```

## Measured performance

These are medians of three streaming requests per workload on a Ryzen 7 5700X with 96 GiB DDR4-3200 and an RX 7900 XTX capped at 283 W. All three servers used the same UD-Q4_K_XL shards, a 32,768-token context, one client and up to 512 output tokens. Moeon used the [standard hotspot thresholds](setup.md#thermal-management) of 86 °C for large prefills and 90 °C for decode. Rates are tokens per second and include cooling pauses. The record counts below use Moeon's actual input lengths. Pyroclast and llama.cpp results come from the [earlier comparison](results/am4-qwen4-ud-q4-k-xl.json).

| Workload | Moeon v0.4.1 | Pyroclast 0.7.2 | llama.cpp b13762 Vulkan |
| --- | ---: | ---: | ---: |
| 5,551 tokens, prefill | 6,309 | 6,049 | 2,590 |
| 5,551 tokens, decode | 236 | 230 | 138 |
| 22,196 tokens, prefill | 6,543 | 6,083 | 2,592 |
| 22,196 tokens, decode | 227 | 224 | 139 |
| Short question, decode | 261 | 261 | 137 |
| Sampled TypeScript, decode | 322 | 291 | 178 |

Moeon’s median time to first token was 0.88 s at 5,551 tokens and 3.39 s at 22,196 tokens. Cooling pauses during the longer prefills ranged from 8.9 to 26.0 ms. The GPU hotspot peaked at 82 °C during the Moeon run. The servers use different backends and can generate different text. With just three runs, treat small differences as ties.

Moeon passed 9 of 12 follow-up checks, including all four tool calls. In all three misses, the model wrapped JSON in Markdown fences when the request required a bare value. Pyroclast passed 8 and llama.cpp passed 10. The coding case measures speed only. See the [request settings and individual measurements](results/am4-v041-qwen4-defaults.json) for prompt lengths, output lengths, launch arguments and hardware data.
