# Qwen3.8 Flash Next and Agnes 3.1 Pro

Moeon has an experimental text path for mixed-quant GGUF v3 files. Qwen3.8 and Agnes use the CPU by default. On an RX 7900 XTX, `--gpu` places the large dense matrices on the card. Add `--hot N` to place the first N routed experts of **each** layer there as well. [Qwen4](qwen4.md) defaults to a dedicated Radeon server. Use `--reference` with Qwen4 to select the text path described here.

| Model argument | Text blocks | Active experts | Status |
|---|---:|---:|---|
| `qwen3.8fn` or `Qwen3.8-Flash-Next` | 48 | 10 of 512 | Tested on CPU and Radeon with [Unsloth UD-Q3_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-Q3_K_XL) |
| `agnes-3.1-pro` or `agnes3.1pro` | 56 | 10 of 512 | Tested on CPU and Radeon with the [67G mixed quant](#run-agnes-31-pro) |
| `qwen4` or `qwen4-35b-a3b` | 40 | 8 of 256 | [UD-Q4_K_XL on Radeon](qwen4.md), CPU reference with `--reference` |

## Run Qwen3.8

Use the [normal build requirements](setup.md#requirements). A CPU-only build can skip the HIP compiler with `MOEON_CPU_ONLY=1 cargo build --release --locked`. The examples use a separate build directory so an existing service can keep its own binary.

```bash
cargo build --release --locked --target-dir target/flash
bin=target/flash/release/moeon
root="$HOME/opt/models/Qwen3.8-Flash-Next-GGUF"
model="$root/UD-Q3_K_XL"
export RAYON_NUM_THREADS=8
```

If you need the checkpoint, the Hugging Face CLI can fetch just this quant. Allow **83.32 GiB** for the files, plus headroom for staging and builds. Keep all four shards, including the small metadata-only first file.

```bash
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision f5d175de2cf7f720d45d6064019a81fcf056e986 \
  --include 'UD-Q3_K_XL/*.gguf' --local-dir "$root"
```

Use a directory containing one quant or provide one of its numbered shards. `MOEON_MODEL` also works. Files must remain immutable while mapped. A plain inspection checks the directory, shard sequence, metadata, tokenizer, block schedule, shapes, storage types and bounds. It cannot verify the weight contents. Check the publisher's hashes separately. Add `--load` for one complete forward pass.

```bash
"$bin" inspect qwen3.8fn --model-dir "$model"
"$bin" inspect qwen3.8fn --model-dir "$model" --load
"$bin" run qwen3.8fn --model-dir "$model" -n 16 \
  -p 'Respond with only the result of 12+30.'
"$bin" run qwen3.8fn --model-dir "$model" --gpu --hot 128 \
  --raw --show-tokens -n 12 -p 'The capital of Finland is'
```

The CLI uses greedy decoding. Chat formatting defaults to thinking off. `--think` selects medium effort. `--raw` encodes plain text without inserting chat tokens and `--show-tokens -n 0` prints prompt IDs without running inference. Text goes to stdout and timings to stderr. Decode throughput excludes the first token, which comes from prompt evaluation.

## Memory and placement

The 83.32 GiB Qwen quant includes a 26.82 GiB n-gram embedding table. Moeon memory maps it and reads 16 selected rows per token. On Linux it asks the kernel to suppress readahead for the table. The other weights occupy about 56.50 GiB on disk. A small prompt can run with fewer resident pages, but paging can dominate latency. Leave RAM for the operating system, KV history, recurrent state and other applications.

`inspect` estimates GPU storage from the actual tensor formats. For this quant the dense weights use 3,721 MiB and each additional expert per layer costs about 104.64 MiB in total. With `--gpu --hot 128` the weights use about 16.7 GiB. Keep additional VRAM free for scratch buffers and the driver. Reduce `--hot` if needed. If another model occupies the card, run on the CPU or free the card first.

The host and GPU evaluate disjoint sets of experts concurrently. The final reduction follows the router's order. Dense Q8_0 and Q6_K weights and supported routed experts keep their packed formats on the GPU. Other dense matrices expand to FP32 during loading. Activations and recurrent state use FP32. Different hardware or placement can change rounding and generated text.

With `--gpu --hot N`, the optional `--pin M` assigns another M experts per layer to the GPU using page-locked host RAM. The GPU can swap frequently used experts into the N VRAM slots. The CPU handles the remaining experts. The sum of N and M cannot exceed 512 for Qwen3.8FN or Agnes. Pinned memory cannot be paged out, so start without `--pin` on a memory-constrained machine.

## Serve text chat

```bash
"$bin" serve qwen3.8fn --model-dir "$model" --port 8081 --context 8192 --gpu --hot 128
```

Send a request from another terminal.

```bash
curl -sS http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8fn","messages":[{"role":"user","content":"Reply with the word hello."}],"temperature":0,"max_tokens":16}'
```

- The server provides `/health`, `/stats`, `/status`, `/v1/models` and `/v1/chat/completions`. It runs one request at a time with a bounded queue. Send the full message history on every request.
- Supply an optional initial system message and user or assistant turns ending in a user message. The API accepts strings or arrays of text parts, SSE streaming, stop strings, seed, temperature, top-k, top-p and min-p. Thinking can be enabled using `"reasoning_effort":"medium"`. Assistant history can include `reasoning_content`. Set `chat_template_kwargs.preserve_thinking` to false to omit prior reasoning.
- This text path does not support tools, images, concurrent decoding, KV spill, expert profiles or speculative decoding. An optional MTP layer in the checkpoint is excluded from trunk inference.
- Prompt batches contain up to 16 tokens. KV history grows with the input. The maximum in model metadata describes the architecture. Long-window performance and accuracy have not been established for these models.

### Qwen3.8FN prompt reuse

The CPU and Radeon servers can reuse the last conversation by default. A follow-up whose token IDs match the live conversation skips the already evaluated prompt and reply. If only the last prompt matches, Moeon restores its recurrent state and evaluates the new suffix. An exact retry can use the saved prompt scores and sample a new reply. Changing an earlier message, shortening the prompt or restarting the server causes a fresh evaluation.

The server keeps one snapshot in host RAM. It shares the active attention history and needs **115 MiB** of additional budget for recurrent state, scores and token IDs. The default `--cache-mib 1024` covers it. Below 115 MiB, Moeon evaluates each request from scratch. Use `--cache-mib 0` to turn off reuse, for example when unrelated clients share the server. The cache is shared across requests to this process and never written to a cache file.

Check `usage.prompt_tokens_details.cached_tokens` or `timings.cache_n`. The total input length is `timings.prompt_n + timings.cache_n`. For streaming, set `"stream_options":{"include_usage":true}` to receive usage in the final event.

On the Ryzen 7 5700X and RX 7900 XTX, the follow-up reached its first text **2.9× faster**. These are medians of three warmed, single-client streaming runs per build using UD-Q3_K_XL, eight Rayon threads, `--context 8192 --gpu --hot 128` and greedy sampling. Time to first text excludes the initial role-only event.

| Request | Tokens reused | First text before | First text with reuse |
|---|---:|---:|---:|
| New chat | 0 of 46 | 2.507 s | 2.517 s |
| Follow-up | 49 of 74 | 4.018 s | 1.373 s |
| Exact retry of follow-up | 74 of 74 | 4.022 s | 0.011 s |

The follow-up evaluated 25 new tokens. Prefill throughput for evaluated tokens was 18.42 tok/s before and 18.22 tok/s with reuse. Decode was 7.63 and 7.68 tok/s respectively. The gain comes from skipping repeated work. These short exchanges do not establish long-context throughput. See the [prompts, settings and individual timings](results/am4-qwen38fn-prompt-reuse.json).

## Run Agnes 3.1 Pro

Follow the [build requirements](setup.md#requirements) and a separate output directory. The tested mixed quant is [Me-Daniel’s 67G GGUF](https://huggingface.co/Me-Daniel/Agnes-3.1-Pro-GGUF/tree/a928bf2f50abe70ee65a02e9209828c500f0fa18). This is a third-party conversion. Despite the filename, the three text shards together need **90.10 GiB**. Allow extra space for downloads and builds. Keep the vision projector outside this directory. This backend serves text only.

```bash
cargo build --release --locked --target-dir target/agnes
bin=target/agnes/release/moeon
agnes="$HOME/opt/models/Agnes-3.1-Pro-GGUF/67G"
export RAYON_NUM_THREADS=8
```

Skip the download if you already have this quant. The [SHA-256 manifest](agnes-3.1-pro.sha256) covers the three text shards at this revision.

```bash
hf download Me-Daniel/Agnes-3.1-Pro-GGUF \
  --revision a928bf2f50abe70ee65a02e9209828c500f0fa18 \
  --include 'Agnes-3.1-Pro-67G-*-of-00003.gguf' --local-dir "$agnes"
(cd "$agnes" && sha256sum --check -) < docs/agnes-3.1-pro.sha256
```

Moeon looks in `~/opt/models` and then `~/models` for `Agnes-3.1-Pro-GGUF/67G`. Use `--model-dir` to point to a different directory or to any shard. An explicit path takes precedence over `MOEON_MODEL`, which takes precedence over automatic discovery.

```bash
"$bin" inspect agnes-3.1-pro
"$bin" run agnes-3.1-pro --raw --show-tokens -n 16 -p 'The capital of Finland is'
```

Free the GPU before using the Radeon. On the RX 7900 XTX, this checkpoint uses 4,088 MiB for dense weights and another 117.14 MiB per expert kept in every layer. With 128 experts per layer, the whole process used about 19.7 GiB of VRAM during the short tests. The 26.82 GiB n-gram table stays memory mapped.

```bash
target/agnes/release/moeon --model agnes-3.1-pro --gpu --hot 128 --port 8081 --context 8192
```

The foreground server listens on localhost. Send a request from another terminal using the model ID `agnes-3.1-pro`.

```bash
curl -sS http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"agnes-3.1-pro","messages":[{"role":"user","content":"Respond with only the result of 12+30."}],"temperature":0,"max_tokens":12}'
```

### Checkpoint and verification

[Agnes 3.1 Pro](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro/blob/dee00f89ec797912d6edc350e737b75887aa23d1/config.json) and [Qwen3.8 Flash Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) share a 2,560-wide text trunk, four residual streams, gated DeltaNet, sparse attention every fourth block and a hashed n-gram table. Agnes has eight more blocks and uses 4× YaRN with an original context of 262,144 and a configured maximum of 1,000,000. Its chat formatter reads the initial quoted system string from the embedded template. Moeon never executes model-supplied Python or Jinja.

The three shards contain a mix of formats. Most routed gate and up matrices use IQ3_XXS. The down matrices use IQ4_NL. Other tensors include IQ4_XS, Q6_K and Q8_0. The tensor shapes and tokenizer must match this architecture. The published file size includes a large embedding table.

Agnes prepends a fixed system instruction. The text server can reuse a snapshot of the checkpoint's own tokens. It compares token IDs before reuse and keeps the caller's system text and messages out of that snapshot. The first request evaluates the template. Later replies expose the shared token count in `usage.prompt_tokens_details.cached_tokens` and `timings.cache_n`. Add `timings.prompt_n` to `timings.cache_n` to recover the full prompt length.

On the Ryzen 7 5700X and RX 7900 XTX, CPU and Radeon with 128 resident experts produced the same 16 token IDs beginning with ` Helsinki`. Each backend matched all 248,320 final logits bit for bit when comparing serial and batched evaluation of the same multilingual prompt. The cached and fresh paths also matched for a different question and its next token after a cancelled request. The HTTP checks covered ordinary and streaming replies, stop strings, arithmetic, Helsinki, multi-turn recall and rejection of tools.

## Qwen verification

The full UD-Q3_K_XL test used the four SHA-256 verified files at the revision above. The loader found 1,224 tensors. Separate checks of Unsloth UD-IQ3_XXS and Bartowski Q3_K_M covered their GGUF headers only.

- On a Ryzen 7 5700X and RX 7900 XTX, the CPU, `--gpu` and `--gpu --hot 160` produced identical 16-token greedy continuations of `The capital of Finland is`, starting with ` Helsinki`. On this short prompt, a warmed dense-only run decoded 5.71 tokens/s and a run with 160 resident experts per layer decoded 6.08 tokens/s. These are single-run checks with eight Rayon threads. Disk cache state affects results.
- On the same 21 input positions, CPU and Radeon with 160 resident experts matched all top-1 choices from llama.cpp b13762 CPU with FP32 KV. An FP64 replay of the same model equations with FP32 dequantized weights also agreed on all 21 choices. This short comparison does not establish accuracy on long prompts.
- Both CPU and Radeon passed the serial versus batched replay, answered `12+30` with `42` and passed streaming, non-streaming and stop-string checks. CPU tests also covered multi-turn chat and cancellation.
- On CPU and on Radeon with 128 resident experts per layer, prompt reuse matched all 248,320 logits bit for bit against fresh evaluation on the same backend. The test covered retrying a prompt, continuing a reply, editing the reply, cancelling a partially evaluated follow-up and comparing the next step after restoration.

Run the hardware checks only on a free supported card. The replay compares all final logits bit for bit between serial and batched evaluation on the same backend. Set `MOEON_FLASH_GPU=1` and optionally `MOEON_FLASH_HOT=128` for the Radeon replay.

```bash
cargo test --locked -p moeon-core --lib flash::
MOEON_FLASH_MODEL="$model" MOEON_FLASH_FAMILY=qwen3.8fn \
  cargo test --release --locked -p moeon-core --lib batch_and_serial_logits_agree -- --ignored
MOEON_FLASH_MODEL="$model" \
  cargo test --release --locked -p moeon-core --lib flash_next_prompt_reuse_matches_fresh_logits -- --ignored
cargo test --release --locked -p moeon-core --lib flash::gpu:: -- --ignored --test-threads=1
```

The quantization tests check packed blocks against ggml reference fingerprints and compare optimized CPU products with a portable implementation. IQ codebooks and GGML format definitions follow [ggml](https://github.com/ggml-org/llama.cpp/tree/b13762/ggml/src) under its [MIT notice](../third_party/ggml-LICENSE). Model files retain their publishers' licenses.
