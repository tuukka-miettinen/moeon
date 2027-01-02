# Set up Moeon on AM4

This Linux guide covers both NemoChonk checkpoints. For PowerShell, see [Windows 11 setup and limitations](../README.md#windows-11). For the experimental Qwen4 35B A3B server, see [Qwen4 setup and usage](qwen4.md).

Extract the source archive or use a checkout of the version you want to test. Run the [quick start](../README.md#quick-start) from that directory with an idle RX 7900 XTX. Run the server, smoke test and standalone benchmarks one at a time.

## Requirements

- Linux x86-64, a 24 GiB RX 7900 XTX (gfx1100) visible to HIP, and at least 50 GiB of available host RAM. The AM4 profile uses AVX2, FMA and F16C. The test machine has a Ryzen 7 5700X and 96 GiB of DDR4-3200.
- Access to `/dev/kfd`, the GPU render node, AMD GPU temperature sensors and the Ryzen `k10temp` sensor.
- Rust 1.90 or later with Cargo, HIP, and Clang and LLD with AMDGPU support. A fresh v0.1.0 source export built successfully with both Rust 1.90.0 and 1.99.1 on Ubuntu 26.04.1 with HIP 7.1 and Clang/LLD 21.1.8. The performance measurements use Rust 1.99.1. If detection fails, set `MOEON_CLANG`, `MOEON_LLD` and `MOEON_HIP` to the compiler, linker and `libamdhip64` library paths.
- Both GGUF shards of **NemoChonk Nano 95B A7B Preview MXFP4_MOE**, either the default Uncensored release or the [original](#original-nemochonk). A standalone download takes about 50 GiB on disk, separate from the RAM requirement. Keep other GGUFs outside the shard directory.
- The download and HTTP examples use `curl` and `sha256sum`. The optional demo and test scripts use the Python standard library. The tests ran on Python 3.14.4. Use Python 3.10 or later for replay comparisons.

## Get the model

Start in the source directory. The [AtomicChat model folder](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/tree/2d97c7fa3125be8cd9be881d815518bfcdbe8d71/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE) contains both shards. Review the [upstream weight license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). The source preview contains no model files. Keep weights, expert profiles and private prompts outside Git.

If you already have both files, set `MOEON_MODEL` to their directory and skip the download. Otherwise use this pinned revision.

```sh
export MOEON_MODEL="$HOME/models/nemochonk-mxfp4"
mkdir -p "$MOEON_MODEL"
repo=https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF
rev=2d97c7fa3125be8cd9be881d815518bfcdbe8d71
name=NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE
for part in 00001 00002
do
    file="$name-$part-of-00002.gguf"
    curl -fL --retry 3 -C - -o "$MOEON_MODEL/$file" "$repo/resolve/$rev/$name/$file"
done
```

Verify [both SHA-256 checksums](nemochonk.sha256) before loading. Run this from the source directory and check that both lines end in `OK`.

```sh
manifest="$PWD/docs/nemochonk.sha256"
(cd "$MOEON_MODEL" && sha256sum -c "$manifest")
```

### Original NemoChonk

The [original AtomicChat MXFP4_MOE pair](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/tree/2124c7d6cc46cd6d864b9b4816c8ddd9e735d923/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE) is a GGUF conversion of [Mistral's Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). Use one of the following installations.

**If you already have the pinned Uncensored pair**, keep it and save about 49 GiB with the compact installer. Run this once with `MOEON_MODEL` pointing to the existing pair and a new destination directory.

```sh
export MOEON_ORIGINAL_MODEL="$HOME/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE"
python3 tools/nemochonk_original.py "$MOEON_MODEL" "$MOEON_ORIGINAL_MODEL"
```

The installer reads the original headers and 100 Q8 output projections over HTTPS, and checks the full SHA-256 of both logical shards of each release. The other 948 tensors are byte-identical. The compact directory adds about 832 MiB and references the base through its `shared` symlink. Keep the Uncensored pair in place. The projection file alone is incomplete. Use the full download if you need to move the original independently.

**For a standalone installation**, use an empty directory and verify both checksums before loading.

```sh
name=NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE
export MOEON_ORIGINAL_MODEL="$HOME/models/$name"
mkdir -p "$MOEON_ORIGINAL_MODEL"
repo=https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF
rev=2124c7d6cc46cd6d864b9b4816c8ddd9e735d923
for part in 00001 00002
do
    file="$name-$part-of-00002.gguf"
    curl -fL --retry 3 -C - -o "$MOEON_ORIGINAL_MODEL/$file" "$repo/resolve/$rev/$name/$file"
done
manifest="$PWD/docs/nemochonk-original.sha256"
(cd "$MOEON_ORIGINAL_MODEL" && sha256sum -c "$manifest")
```

The two releases work with the same [Q8_0 draft head](#optional-multi-token-prediction) and [BF16 vision projector](#image-input).

## Build and verify

```sh
cargo build --release --locked
target/release/moeon --version
target/release/moeon devices --check
target/release/moeon inspect nemochonk
cargo run --release --locked --example smoke -- --long
```

The smoke test checks generation, packed sessions, prefix restoration and retrieval beyond 2,048 tokens. For CPU tests after fetching the locked dependencies, run `MOEON_CPU_ONLY=1 cargo test --workspace --locked --offline`.

## Start the server

Choose the checkpoint at startup. Run one of these commands with a release binary on your PATH, or use `target/release/moeon` from the checkout.

| Command | Checkpoint |
|---|---|
| `moeon` | Uncensored by default |
| `moeon --model nemochonk-original` | Original |
| `moeon vibe` | Uncensored with the [Vibe coding prompt](#vibe-coding-prompt) |
| `moeon vibe --model nemochonk-original` | Original with Vibe |
| `moeon serve --model nemochonk-original --port 8081` | Original with custom server options |
| `moeon inspect nemochonk-original` | Verify the original without starting a server |

Explicit `--model-dir` wins, followed by `MOEON_MODEL` for `nemochonk` or `MOEON_ORIGINAL_MODEL` for `nemochonk-original`. Otherwise the CLI searches `~/opt/models` then `~/models` for the release's directory name. Existing `moeon serve nemochonk` commands remain valid. The binary runs in the foreground. Stop it with Ctrl+C before changing checkpoints or prompts. A restart clears the in-memory cache. `GET /health` reports the loaded `checkpoint` and whether `vibe` is enabled. Keep using `nemochonk` as the API model ID.

For the AM4 settings, run the launcher below. Append `--model nemochonk-original` for the original checkpoint.

```sh
sh examples/am4-xtx.sh --port 8080
```

The [AM4 launcher](../examples/am4-xtx.sh) configures the raw `serve` command for a dedicated 24 GiB GPU. Both start on `127.0.0.1:8080` with eight slots, a 65,536-token context per conversation and the default Moeon profile.

| Setting | AM4 launcher | Direct `moeon serve nemochonk` |
|---|---:|---:|
| Maximum tokens in a batch | 16,384 | 2,048 |
| Average resident experts per routed layer | 174 | 144 |
| Prefix retention budget | 512 MiB | 1,024 MiB |
| CPU temperature monitoring | On | Off in standard mode |
| Adaptive neural drafting with a draft head | On | Off |

The launcher supplies `--batch`, `--hot` and `--cache-mib`. Set `MOEON_BATCH`, `MOEON_HOT` and `MOEON_CACHE_MIB` before running it to change those values. Other options such as `--port`, `--slots`, `--context` and `--prefill` go directly after the script name. To see the underlying options, run `target/release/moeon serve --help`.

Keep the API on loopback because it has no authentication. After loading, try a request from a second terminal.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 2+2? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":16}'
```

Check for `"status":"ok"`, version `0.4.0` and `"precision_profile":"fast"` in the health response. The reply should contain `4` in `choices[0].message.content`. Use `http://127.0.0.1:8080/v1` with model `nemochonk`. See [Pi and Hermes](agents.md) for client configuration and tool checks.

The default context limit is **65,536 tokens per conversation**, including the formatted prompt and reply. Set `--context` up to 1,048,576 to change it. The AM4 launcher's 16,384-token batch is the largest chunk processed at once. Longer prompts use several chunks. At a million tokens (1,048,576), the KV cache alone needs 10 GiB or 11.25 GiB with the draft head. Pages grow on demand and share VRAM with other conversations and experts. As the cache grows the server can release GPU expert slots, which can slow generation.

### Vibe coding prompt

`moeon vibe` starts the server with the coding instructions from [jackjusko’s NemoChonk Vibe template](https://huggingface.co/jackjusko/NemoChonk-Nano-95B-Vibe-Chat-Template/blob/cdcbe37d0a0f58c1f40d553c8aa1a2d9c45959be/chat_template.jinja). The instructions ask the model to keep edits focused, use tools carefully, verify changes and summarize the result. They apply to every conversation on that server. The client still decides which tools to expose and execute.

Use Vibe with a client that provides tools. In a chat without tools, we saw NemoChonk respond to a coding request with a plan and stop. Asking it to paste the source inline produced code. For ordinary chat, start with the standard prompt.

Moeon appends the static guidance once after leading system and developer messages, or creates a system message if none exists. It keeps the native tool and image format and leaves `reasoning_effort` off by default. Review the instructions first if your agent already sets rules for tool use or instruction priority. The two sets of rules can conflict.

The guidance occupies about 3,700 context tokens and can slow down the first reply. Later turns can reuse the prefix. The model weights, API model ID and endpoint stay the same. To return to the standard prompt, stop the foreground process and run `moeon` or `moeon --model nemochonk-original`.

- `moeon vibe --port 8081` accepts the same server options as `moeon serve --vibe --port 8081`.
- `sh examples/am4-xtx.sh vibe` uses the AM4 launcher. A service using that launcher can set `MOEON_VIBE=1`.
- The first Vibe start uses `curl` to fetch the pinned 20 KiB template from Hugging Face. Moeon checks it with `sha256sum` on every Vibe start and reads only the text inside `vibe_block`. It never executes Jinja. Standard startup skips the download and cache entirely.
- For offline use, copy the [pinned template](https://huggingface.co/jackjusko/NemoChonk-Nano-95B-Vibe-Chat-Template/raw/cdcbe37d0a0f58c1f40d553c8aa1a2d9c45959be/chat_template.jinja) to `$XDG_CACHE_HOME/moeon/vibe-cdcbe37d0a0f.jinja` (by default `~/.cache/moeon/vibe-cdcbe37d0a0f.jinja`). If verification fails, remove that file and start Vibe again while online.

### Keeping inactive prompts in RAM

The GPU prefix cache retains up to 24 checkpoints within `MOEON_CACHE_MIB`. To keep more experts in VRAM while reusing older prompts, leave the GPU cache small and add an optional second tier with `MOEON_HOST_CACHE_MIB`. It can hold up to 64 checkpoints and accepts 0–8,192 MiB of pinned system RAM. The default is zero. Allow enough free RAM for the model, live KV spill and this extra cache.

```sh
MOEON_CACHE_MIB=512 MOEON_HOST_CACHE_MIB=7680 sh examples/am4-xtx.sh
```

The server saves displaced checkpoints or entries too large for the GPU cache to this tier when space permits. A hit can require copying pages back over PCIe. Check `prefix_cache_bytes`, `host_prefix_bytes`, `host_prefix_hits`, `host_prefix_stores` and `vram_experts` in `/stats`. Changing expert residency can change which jobs run on the CPU and affect generated text. [Live KV spill](#keeping-older-live-kv-pages-in-ram) has its own budget.

### Optional multi-token prediction

For speculative decoding, download the [Unsloth Q8_0 draft head](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) outside the shard directory. Its SHA-256 is `634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce`. Set this before launching the server. Keep `MOEON_MODEL` pointed at the original shards.

```sh
export MOEON_MTP=/path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

The separate GGUF needs the 41-block layout with the prediction layer at block 40. The loader checks its tokenizer and both shared vocabulary matrices. Allow about 1.68 GiB of extra VRAM plus one extra KV layer. The target model verifies proposals. The AM4 launcher enables [adaptive drafting](agents.md#checking-speculative-output) for a single greedy request or a sampled request with an explicit `seed`. Leave `MOEON_MTP` unset to use source lookup alone.

### Image input

Download the [AtomicChat BF16 Pixtral projector](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/blob/2d97c7fa3125be8cd9be881d815518bfcdbe8d71/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf) outside the two-shard model directory. Its SHA-256 is `89b57b7d5c2a9b0085b7ea87cef42567d34dcf51c0918cce0d7f29bcd18fc4fd`. Set `MOEON_MMPROJ` to its path or pass `--mmproj` to the server. The flag takes precedence. Without a projector the server remains text-only.

```sh
sh examples/am4-xtx.sh --mmproj /path/to/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
```

Check for `"vision": true` in `/health`. The projector adds about 3.2 GiB of pinned system RAM. GPU weight and activation buffers are temporary. Decoded image data and embeddings share a separate 256 MiB cache. The server checks the original compressed bytes for an exact match and keeps different images separate in the prefix cache. `/stats` counts fresh encodings in `image_projections`.

Send a user or tool message with an array of content parts. Save a screenshot as `screenshot.png` and run the following in a second terminal.

```sh
python3 - screenshot.png <<'PY'
import base64, json, pathlib, sys, urllib.request
data = base64.b64encode(pathlib.Path(sys.argv[1]).read_bytes()).decode()
parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
         {"type": "text", "text": "Transcribe the error message in this screenshot."}]
body = {"model": "nemochonk", "messages": [{"role": "user", "content": parts}], "max_tokens": 256}
req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                             json.dumps(body).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(req) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
PY
```

Use inline PNG, JPEG or WebP data. The server never fetches a remote URL or opens a client-supplied filename. Each file can contain up to 10 MiB of compressed data and 16,777,216 pixels, with at most 16,384 pixels per side. The whole JSON body must fit in 16 MiB and can include up to 16 images across all user and tool messages.

Moeon scales the longest side down to at most 1,540 pixels. A square image at this limit takes 3,080 positions including row breaks and the end marker. If the combined images would exceed 8,192 positions, Moeon keeps small images at their usual size and shares the remaining budget among the larger images. Four 1,540-pixel squares use 7,920 positions together. All four stay in order. Send a crop separately if you need to read fine print.

The response includes these positions in `usage.prompt_tokens` and reports them separately in `usage.prompt_tokens_details.image_tokens`. For streaming, set `stream_options.include_usage` to true.

Run `python3 tools/vision.py --full` on an idle server with at least two slots, prefix caching and a context of at least 8,192 tokens. It checks inline input validation, picture identity, repeated prompts, simultaneous requests, the largest image grid and a follow-up after four large images in a tool result. With the optional MTP head it also compares a two-picture response at draft depths zero and three.

To check image input after a long [cached log](#keeping-older-live-kv-pages-in-ram), launch with the projector, MTP head and enough cache for the history. Run `python3 tools/vision.py --history 32768 --marker 418023` on a fresh server. The test puts a code near the beginning, appends red and blue pictures one at a time and requires both the correct color and the code in each answer. It repeats both prompts with the draft setting reversed and checks for exact reuse. If you already ran the 5% retrieval test below on an image-enabled server, use `--history 1048320 --marker 418023 --reuse-history` to check the same log.

With two or more slots the scheduler can advance short text prompts and ongoing replies between image encoder layers. A second cold picture waits for its turn. To measure the largest gap in a streaming response while the server encodes a full-size image, run `python3 tools/interleave.py --image --tokens 384`. Add `--long-first` to submit the image first. Each test expects one new projection, so use a fresh marker on a warm server. Set `MOEON_INTERLEAVE=0` to disable interleaving for both text and images.

The preprocessing and model layout follow the [MIT-licensed Pyroclast reference](../third_party/Pyroclast-LICENSE).

### Keeping older live KV pages in RAM

On a machine with spare system RAM, this command expands the context limit. For repeated edits near the end of a full window, use the larger prefix budget below.

```sh
sh examples/am4-xtx.sh --context 1048576 --kv-spill 8 --kv-window 32
```

`--kv-spill` sets a shared budget in GiB of **page-locked host RAM**. The default is zero. `--kv-window` accepts 1–256 blocks of 4,096 tokens per live conversation. The default keeps at least eight recent blocks on the GPU. At the start of each pass the engine can move complete older blocks into the remaining budget. If the budget fills, later blocks stay in VRAM. Reserve space for the model, the operating system, your other applications and any inactive prefix cache before choosing this budget.

The example keeps at least 131,072 recent positions in VRAM and allows up to 8 GiB in host RAM. The engine copies KV bytes without converting them. When space permits, the GPU keeps a copy of the index keys for each transferred block. Those keys occupy one fifth of the block, so 8 GiB of live host pages can save about 6.4 GiB of GPU payload before temporary buffers and allocation overhead.

Budget additional RAM beyond the 50 GiB text-only requirement. In the [v0.1.0 full-window check](performance.md#full-window-retrieval-and-edits), the 96 GiB host started with about 76 GiB available and reached a low of 20.7 GiB. This run used the draft head, 8 GiB for KV spill and the larger [prefix retention budget](#retaining-a-million-token-conversation). It also used a lower hotspot setting than the [current AM4 defaults](#thermal-management).

A wide prefill can stage one attention layer at a time into two temporary GPU buffers. While one is in use, the next one loads. During generation the GPU can search its local index and gather the selected keys and values once per query across heads. A short edit to a long prompt can use the same strategy when the index is resident and the selected rows fit in the attention workspace. The engine can also read mapped RAM directly when space is tight. PCIe traffic can slow generation. `MOEON_HOST_CACHE_MIB` separately controls storage of inactive prefixes, from 0 MiB (default) to 8,192 MiB. Check `host_prefix_bytes` and `host_prefix_hits` in `/stats` to see whether this cache helps.

`/stats` reports the current shared allocation in `kv_spill_bytes`, the device index for those pages in `kv_index_bytes`, cumulative writes to RAM in `kv_spill_written_bytes` and cumulative layer copies back to VRAM in `kv_staged_bytes`. Snapshots can retain blocks after a request ends. Direct mapped reads, including selected rows gathered during generation or an edit, are excluded from the staging counter.

To exercise the full window on a local server with the settings above, run `python3 tools/replay.py --cases 1m --require-cold --tokens 128 --rounds 1`. This opt-in case reserves the final 128 positions for the reply. It can take much longer than a 16K prompt.

For a shorter check of drafting with live KV in RAM, enable MTP and start the server with `MOEON_CACHE_MIB=1024 sh examples/am4-xtx.sh --kv-spill 1 --kv-window 1`. Then run `python3 tools/draft.py --cases jobs-32k --depths 0 3 auto --rounds 2` against the idle server. It warms a 32,279-token prompt, disables source lookup and checks the full response and finish reason across draft depths. Each trial reports the number of cached tokens, live bytes in RAM, GPU index bytes and accepted proposals.

For [mixed draft settings](agents.md#verify-drafting), start with a fresh server or allow enough prefix cache for exact hits on each prompt. A previous long conversation can occupy most of the default 512 MiB cache even when the server is idle.

### Retaining a million-token conversation

The live KV spill budget and the prefix cache serve different purposes. To reuse the prefix after an edit, allow room for a full checkpoint. With MTP, a full window contains 11.25 GiB of pages plus the index, recurrent state and metadata. The retention budget counts both live GPU and spilled pages. It does not allocate the entire budget at startup or increase the pinned RAM limit. Sharing a prefix between snapshots counts each shared allocation once.

The [measured full-window run](performance.md#full-window-retrieval-and-edits) used the Q8_0 draft head, a local expert profile and an 82 °C hotspot target. The command below uses the [standard AM4 thresholds](#thermal-management). Run the server in one terminal and the clients in another. A cold full-window test can take several minutes.

```sh
MOEON_CACHE_MIB=16384 sh examples/am4-xtx.sh --context 1048576 --kv-spill 8 --kv-window 32
# From a second terminal, check a code near the beginning and change the final instruction.
python3 tools/context.py --lengths 1048320 --marker 418023 --percent 5 --edit
```

Keep the server running to check several clients and neural drafting against that same log. Use at least four slots and load the matching MTP head. The first command checks the cached approval code, then gives each client a different final instruction. The second replaces the retrieval question with a Rust task and checks the reply and finish reason with drafting disabled, fixed at three guesses and automatic. It also checks the number of proposals, acceptances and target passes. Source lookup is off during this comparison.

```sh
python3 tools/branches.py --marker 418023 --history 1048320 --reuse-history --length 1048448 --clients 4
python3 tools/draft.py --marker 418023 --history 1048320 --cases rust --depths 0 3 auto --rounds 1
```

The history length refers to the original log including its question. Leave room for the new question and answer. Both `branches.py` and `interleave.py` check a cold history by default. With `--reuse-history`, they require a hit at least as long as the last retained page boundary. This check uses the server's reply, so a cache miss can still incur a full prefill.

### Testing shorter branches

To test four independent continuations of one cached conversation, use a fresh server with at least four slots. The [branch check](../tools/branches.py) primes a 65,536-token log and submits four extensions at once. Each reply must reuse the history and return the original approval code with its own letter prefix. The report measures new writes to RAM and layer copies back to the GPU across all four requests.

```sh
MOEON_CACHE_MIB=4096 sh examples/am4-xtx.sh --context 131072 --kv-spill 2 --kv-window 1
# From a second terminal
python3 tools/branches.py --clients 4
python3 tools/branches.py --clients 6 --histories 3 --history 16384 --length 20480
```

The second check warms three different 16K logs. It assigns two clients to each log and verifies that every client returns its own letter and the code from the right log. With `--histories`, the first log uses `--marker` and each subsequent marker advances by one, wrapping at one million.

### Reading request timings

Use the timing fields to distinguish the work saved when clients edit a shared history.

| Response field | What it counts |
| --- | --- |
| `timings.cache_n` | Positions restored from an existing model checkpoint. |
| `timings.prompt_n` | All remaining prompt positions for this request. Add this to `cache_n` for the prompt length. |
| `timings.shared_n` | Positions within `prompt_n` evaluated once for several simultaneous clients. Each participating client reports these rows. |
| `timings.cached_text_n` | Tokens from previously encoded text blocks. This saves tokenizer work and can overlap any of the other counts. |
| `timings.prompt_pause_ms` | Cooling included in `prompt_ms` between admission and the first generated token. |
| `timings.predicted_pause_ms` | Cooling included in `predicted_ms` from the first token to completion. |

[HTTP replay](../tools/replay.py) keeps cooling in `prefill_tps` and `decode_tps`. The additional `active_prefill_tps` and `active_decode_tps` subtract only the corresponding cooling time. Scheduling and other work during the request still count. For concurrent requests, [measure cooling across the whole batch](#measuring-cooling-time).

With prefix caching enabled, simultaneous text requests can share a new stretch of at least 192 tokens after an identical history. Several groups can share different stretches in one batch, even when other clients are decoding. The last row stays private so each decoder receives its own prediction. A cached append long enough to share can wait briefly for peers. Exact hits and short edits skip that wait.

### Choosing a prefill profile

**Moeon** is the default (`--prefill fast`). It uses [scaled Q8](precision.md#scaled-q8-in-the-default-profile) in selected projections of layers 0–15 for tiled prompts with at least 320 rows. **Moeon (increased precision)** (`--prefill accurate`) preserves more rounding residuals across the first 20 layers. This slows prefill.

```sh
sh examples/am4-xtx.sh --prefill accurate
```

Both `serve` and `bench` accept `--prefill`. The flag overrides `MOEON_PREFILL`. For example, `MOEON_PREFILL=accurate sh examples/am4-xtx.sh bench --prompt 4096` benchmarks Moeon (increased precision). The `precision_profile` field in `/health`, `/stats` and the benchmark report returns `fast` or `accurate`. Restart the server to change profiles. Cached prompts stay within one engine.

Both use the same quantized model, 16-bit KV cache and single-token decode kernels. They can choose different tokens after processing a prompt. See the [accuracy checks](precision.md#accuracy-requirements) for the measurement method. The separate `fp32` verification build has fixed arithmetic. Omit the flag and unset `MOEON_PREFILL` when using it.

## Thermal management

The [AM4 launcher](../examples/am4-xtx.sh) enables [CPU pacing](performance.md#cpu-pacing-with-the-standard-gpu-settings) with `MOEON_CPU_PACING=1`. Moeon reads the Ryzen `k10temp` sensor, GPU temperatures and GPU fan speed. The [temperature monitor](../crates/moeon-core/src/thermal.rs) pauses inference when any temperature reaches its threshold. Work resumes only when **every** monitored temperature is below its resume threshold.

Use the same AM4 defaults for the service and benchmarks. Leave `MOEON_JUNCTION_C` and `MOEON_QUIET` unset in both the shell and service configuration, including systemd drop-ins. With the fans running, check `/stats` for `gpu_pacing.prefill_junction_c = 86` and `gpu_pacing.junction_c = 90`.

| Sensor | Pause at | Resume below | Stop at |
|---|---:|---:|---:|
| GPU junction (hotspot), decode and small batches | 90 °C | 89 °C | 95 °C |
| GPU junction, large prefill batches | 86 °C | 85 °C | 95 °C |
| GPU memory | 83 °C | 82 °C | 95 °C |
| GPU edge | 76 °C | 75 °C | 95 °C |
| CPU | 85 °C | 84 °C | 90 °C |

During large prefills, Moeon limits queued GPU work between checks and starts cooling 4 °C earlier by default. If the fan reports zero RPM or the reading is unavailable, the junction threshold is at most 74 °C for small batches and 72 °C for large ones. This gives the fans time to start.

**Optional adaptive pacing.** Start with `MOEON_ADAPTIVE_PACING=1 sh examples/am4-xtx.sh` to add checkpoints in batches over 2,048 rows. They begin 6 °C below the prefill threshold and also apply when the fan reading is zero or unavailable. Cooling and stop thresholds stay the same. The option is off by default and has no effect in quiet mode or an FP32 build. In `/stats`, `gpu_pacing.adaptive` reports whether the option is enabled. See the [stress test](handoff.md#adaptive-thermal-pacing) for the throughput cost.

The optional `MOEON_JUNCTION_C` override accepts whole degrees from 65 to 90 °C. For targets below 90 °C, the large-prefill threshold is 3 °C below the target with the fans running. `MOEON_CPU_TARGET_C` accepts values from 60 to 85 °C.

`MOEON_VRAM_C` accepts whole degrees from 65 to 83 °C and requires the GPU sensor labeled `mem`. The default is 83 °C. Quiet mode caps this target at 72 °C. Memory must cool below the target minus 1 °C before work resumes. Check the sensor's resolution when tuning this value. On a card reporting even degrees, lowering the target from 83 to 82 °C starts cooling at 82 instead of 84 °C. Both settings resume at 80 °C or lower.

For quieter operation, `MOEON_QUIET=1` selects [lower thresholds](performance.md#quiet-operation) and adds rest periods based on current temperatures and fan speed.

Temperatures can exceed the targets between checks. Any GPU reading of at least 95 °C or CPU reading of at least 90 °C stops inference, regardless of the targets. A cooling pause that lasts 30 seconds without sufficient cooling also stops inference. Moeon leaves fan controls and power limits unchanged. Keep hardware protections and independent monitoring in place, including during loading and shutdown.

### Measuring cooling time

Run this in another terminal while the server is running.

```sh
curl -fsS http://127.0.0.1:8080/stats
```

`gpu_pacing.junction_c` and `gpu_pacing.prefill_junction_c` show the effective hotspot thresholds at the last fan reading. `gpu_pacing.vram_c` gives the memory threshold. `gpu_pacing.stop_c` applies to every monitored GPU sensor. `cpu_pacing` shows the CPU thresholds when CPU monitoring is enabled.

Look for `sensors` and `cpu_sensor` (current and peak temperatures), `fan_rpm`, `peak_fan_rpm` and `thermal_pause_s` (cumulative seconds). For a single response, `timings.prompt_pause_ms` measures cooling up to the first token and `timings.predicted_pause_ms` measures cooling afterward. Concurrent requests can share a pause. For a batch, compare `thermal_pause_s` before and after the batch.

`thermal_pause_by_trigger_s` counts each pause once. The initial reading determines its category (`junction`, `mem`, `edge`, `other_gpu` or `cpu`). Simultaneous triggers go in `multiple`. A second sensor can keep the engine waiting after the initial trigger cools. The separate `quiet` counter measures proportional rest periods. [HTTP replay](../tools/replay.py) reports the change in each counter from the start to the end of a batch under `usage`.

## Troubleshooting

- **Low VRAM.** Try `MOEON_HOT=160 sh examples/am4-xtx.sh` to keep fewer experts on the GPU. Changing [placement](performance.md#am4-profile) can affect replies. You can also [profile your workload](performance.md#build-a-local-expert-profile).
- **Slow long prompts.** Check [cooling time](#measuring-cooling-time) and the [pause thresholds](#thermal-management). Compare wall and active rates on the same input to see how much time went to cooling.

For performance work, follow the [tuning checklist](optimizations.md#between-optimizations) and [repeatable HTTP measurements](performance.md#repeatable-http-measurements).
