# Set up moeon on AM4

The [quick start](../README.md#quick-start) assumes an idle RX 7900 XTX and a local copy of the model. Run the server, smoke test and standalone benchmarks one at a time.

## Requirements

- Linux x86-64, a 24 GiB RX 7900 XTX (gfx1100) visible to HIP, and at least 50 GiB of available host RAM. The AM4 profile uses AVX2, FMA and F16C. The test machine has a Ryzen 7 5700X and 96 GiB of DDR4-3200.
- Access to `/dev/kfd`, the GPU render node, AMD GPU temperature sensors and the Ryzen `k10temp` sensor.
- Rust 1.90 or later with Cargo, HIP, and Clang and LLD with AMDGPU support. We tested ROCm 7.1 and Clang/LLD 21. If detection fails, set `MOEON_CLANG`, `MOEON_LLD` and `MOEON_HIP` to the compiler, linker and `libamdhip64` library paths.
- Both GGUF shards of **NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE** in one directory. Keep other weights elsewhere. Review the model license and keep weights and private prompts outside Git. [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) is planned.

## Build and verify

```sh
git clone https://github.com/tuukka-miettinen/moeon.git
cd moeon
export MOEON_MODEL=/path/to/nemochonk
cargo build --release --locked
target/release/moeon devices --check
target/release/moeon inspect nemochonk
cargo run --release --locked --example smoke -- --long
```

The smoke test checks generation, packed sessions, prefix restoration and retrieval beyond 2,048 tokens. For CPU tests after fetching the locked dependencies, run `MOEON_CPU_ONLY=1 cargo test --workspace --locked --offline`.

## Optional multi-token prediction

To use speculative decoding with the Q8_0 draft head, set this before launching the server. Keep `MOEON_MODEL` pointed at the original shards.

```sh
export MOEON_MTP=/path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

The separate GGUF needs the 41-block layout with the prediction layer at block 40. The loader checks its tokenizer and both shared vocabulary matrices. Allow about 1.68 GiB of extra VRAM plus one extra KV layer. The target model verifies proposals. Unset `MOEON_MTP` to use source lookup alone.

## Start the server

```sh
sh examples/am4-xtx.sh --port 8080
```

Keep the API on loopback because it has no authentication. After loading, try a request from a second terminal.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 2+2?"}]}'
```

Use `http://127.0.0.1:8080/v1` with model `nemochonk`. See [Pi and Hermes](agents.md) for client configuration and tool checks.

The default context limit is **65,536 tokens per conversation**, including the formatted prompt and reply. Set `--context` up to 1,048,576 to change it. The AM4 launcher's 16,384-token batch is the largest chunk processed at once. Longer prompts use several chunks. At a million tokens (1,048,576), the KV cache alone needs 10 GiB or 11.25 GiB with the draft head. Pages grow on demand and share VRAM with other conversations and experts. As the cache grows the server can release GPU expert slots, which can slow generation.

### Image input

Put the separate **NemoChonk Nano 95B A7B Preview BF16** Pixtral projector outside the two-shard model directory. Set `MOEON_MMPROJ` to its path or pass `--mmproj` to the server. The flag takes precedence. Without a projector the server remains text-only.

```sh
sh examples/am4-xtx.sh --mmproj /path/to/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
```

Check for `"vision": true` in `/health`. The projector adds about 3.2 GiB of pinned system RAM. GPU weight and activation buffers are temporary. Decoded image data and embeddings share a separate 256 MiB cache. The server checks the original compressed bytes for an exact match and keeps different images separate in the prefix cache. `/stats` counts fresh encodings in `image_projections`.

Send a user or tool message with an array of content parts. For example, from a second terminal run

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

Use inline PNG, JPEG or WebP data. The server never fetches a remote URL or opens a client-supplied filename. Each file can contain up to 10 MiB of compressed data and 16,777,216 pixels, with at most 16,384 pixels per side. The whole JSON body must fit in 16 MiB. A request can contain up to 16 images and 8,192 image positions, including end markers. The longest side is scaled down to at most 1,540 pixels. A square image at this limit takes 3,080 positions including row breaks and the end marker.

The response includes these positions in `usage.prompt_tokens` and reports them separately in `usage.prompt_tokens_details.image_tokens`. For streaming, set `stream_options.include_usage` to true.

Run `python3 tools/vision.py --full` on an idle server with at least two slots and prefix caching. It checks inline input validation, picture identity, repeated prompts, simultaneous requests and the largest image grid. With the optional MTP head it also compares a two-picture response at draft depths zero and three.

To check image input after a long [cached log](#keeping-older-live-kv-pages-in-ram), launch with the projector, MTP head and enough cache for the history. Run `python3 tools/vision.py --history 32768 --marker 418023` on a fresh server. The test puts a code near the beginning, appends red and blue pictures one at a time and requires both the correct color and the code in each answer. It repeats both prompts with the draft setting reversed and checks for exact reuse. If you already ran the 5% retrieval test below on an image-enabled server, use `--history 1048320 --marker 418023 --reuse-history` to check the same log.

With two or more slots the scheduler can advance short text prompts and ongoing replies between image encoder layers. A second cold picture waits for its turn. To measure the largest gap in a streaming response while the server encodes a full-size image, run `python3 tools/interleave.py --image --tokens 384`. Add `--long-first` to submit the image first. Each test expects one new projection, so use a fresh marker on a warm server. Set `MOEON_INTERLEAVE=0` to disable interleaving for both text and images.

The preprocessing and model layout follow the [MIT-licensed Pyroclast reference](../third_party/Pyroclast-LICENSE).

### Keeping older live KV pages in RAM

For long conversations on a machine with spare system RAM, try

```sh
sh examples/am4-xtx.sh --context 1048576 --kv-spill 8 --kv-window 32
```

`--kv-spill` sets a shared budget in GiB of **page-locked host RAM**. The default is zero. `--kv-window` counts blocks of 4,096 tokens per live conversation. The default keeps at least eight recent blocks on the GPU. At the start of each pass the engine can move complete older blocks into the remaining budget. If the budget fills, later blocks stay in VRAM. Reserve space for the model, the operating system, your other applications and any inactive prefix cache before choosing this budget.

The example keeps at least 131,072 recent positions in VRAM and allows up to 8 GiB in host RAM. The engine copies KV bytes without converting them. When space permits, the GPU keeps a copy of the index keys for each transferred block. Those keys occupy one fifth of the block, so 8 GiB of live host pages can save about 6.4 GiB of GPU payload before temporary buffers and allocation overhead.

A wide prefill can stage one attention layer at a time into two temporary GPU buffers. While one is in use, the next one loads. During generation the GPU can search its local index and gather the selected keys and values once per query across heads. A short edit to a long prompt can use the same strategy when the index is resident and the selected rows fit in the attention workspace. The engine can also read mapped RAM directly when space is tight. PCIe traffic can slow generation. `MOEON_HOST_CACHE_MIB` separately controls storage of inactive prefixes.

`/stats` reports the current shared allocation in `kv_spill_bytes`, the device index for those pages in `kv_index_bytes`, cumulative writes to RAM in `kv_spill_written_bytes` and cumulative layer copies back to VRAM in `kv_staged_bytes`. Snapshots can retain blocks after a request ends. Direct mapped reads, including selected rows gathered during generation or an edit, are excluded from the staging counter.

To exercise the full window on a local server with the settings above, run `python3 tools/replay.py --cases 1m --require-cold --tokens 128 --rounds 1`. This opt-in case reserves the final 128 positions for the reply. It can take much longer than a 16K prompt.

For a shorter check of drafting with live KV in RAM, enable MTP and start the server with `MOEON_CACHE_MIB=1024 sh examples/am4-xtx.sh --kv-spill 1 --kv-window 1`. Then run `python3 tools/draft.py --cases jobs-32k --depths 0 3 auto --rounds 2` against the idle server. It warms a 32,279-token prompt, disables source lookup and checks the full response and finish reason across draft depths. Each trial reports the number of cached tokens, live bytes in RAM, GPU index bytes and accepted proposals.

Run `python3 tools/draft_batch.py --clients 4` on an idle server with MTP and prefix caching to mix draft settings in a single burst. It compares each coding reply against its solo result with drafting off. It checks that target passes overlap and that the individual proposal and acceptance counts sum to the server totals. Automatic depth can skip neural guesses while three or more agents decode together.

Each response includes `timings.decode_passes` and `timings.speculation`. After the first token, each target pass contributes one token plus the accepted guesses. The request's `speculation.passes` counts passes with proposals for that request. The server's `/stats` counts a shared verification batch once. The `mtp_proposed` and `mtp_accepted` fields count just the neural guesses within the totals.

To reuse the prefix after an edit, allow room for a full checkpoint. The AM4 launcher's default 512 MiB cache is too small for this case. With MTP, a full window contains 11.25 GiB of pages plus the index, recurrent state and metadata. The retention budget counts both live GPU and spilled pages. It does not allocate the entire budget at startup or increase the pinned RAM limit. Sharing a prefix between snapshots counts each shared allocation once.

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

To test four independent continuations of one cached conversation, use a fresh server with at least four slots. The [branch check](../tools/branches.py) primes a 65,536-token log and submits four extensions at once. Each reply must reuse the history and return the original approval code with its own letter prefix. The report measures new writes to RAM and layer copies back to the GPU across all four requests.

```sh
MOEON_CACHE_MIB=4096 sh examples/am4-xtx.sh --context 131072 --kv-spill 2 --kv-window 1
# From a second terminal
python3 tools/branches.py --clients 4
python3 tools/branches.py --clients 6 --histories 3 --history 16384 --length 20480
```

The second check warms three different 16K logs. It assigns two clients to each log and verifies that every client returns its own letter and the code from the right log. With `--histories`, the first log uses `--marker` and each subsequent marker advances by one, wrapping at one million.

Use the timing fields to distinguish the work saved when clients edit a shared history.

| Response field | What it counts |
| --- | --- |
| `timings.cache_n` | Positions restored from an existing model checkpoint. |
| `timings.prompt_n` | All remaining prompt positions for this request. Add this to `cache_n` for the prompt length. |
| `timings.shared_n` | Positions within `prompt_n` evaluated once for several simultaneous clients. Each participating client reports these rows. |
| `timings.cached_text_n` | Tokens from previously encoded text blocks. This saves tokenizer work and can overlap any of the other counts. |
| `timings.prompt_pause_ms` | Cooling included in `prompt_ms` between admission and the first generated token. |
| `timings.predicted_pause_ms` | Cooling included in `predicted_ms` from the first token to completion. |

[HTTP replay](../tools/replay.py) keeps cooling in `prefill_tps` and `decode_tps`. The additional `active_prefill_tps` and `active_decode_tps` subtract only the corresponding cooling time. Scheduling and other work during the request still count. Concurrent requests can observe the same pause. Use the change in `/stats` field `thermal_pause_s` for the whole batch instead of summing per-request waits.

With prefix caching enabled, simultaneous text requests can share a new stretch of at least 192 tokens after an identical history. Several groups can share different stretches in one batch, even when other clients are decoding. The last row stays private so each decoder receives its own prediction. A cached append long enough to share can wait briefly for peers. Exact hits and short edits skip that wait.

### Choosing a prefill profile

The server starts in `fast` mode by default. Choose `accurate` to keep the previous prompt arithmetic and reduce rounding error on long inputs.

```sh
sh examples/am4-xtx.sh --prefill accurate
```

`serve` and `bench` accept `--prefill fast` and `--prefill accurate`. The flag overrides `MOEON_PREFILL`. For example, `MOEON_PREFILL=accurate sh examples/am4-xtx.sh bench --prompt 4096` measures the accurate path. Check `precision_profile` in `/health`, `/stats` or the benchmark report. Restart the server to change profiles. Cached prompts stay within one engine.

Both use the same quantized model, 16-bit KV cache and single-token decode kernels. They can choose different tokens after processing a prompt. See the [accuracy checks](precision.md#accuracy-requirements) for how we measure this. The separate `fp32` verification build has fixed arithmetic. Omit the flag and unset `MOEON_PREFILL` when using it.

## Troubleshooting

- **Low VRAM.** Try `MOEON_HOT=160 sh examples/am4-xtx.sh` to keep fewer experts on the GPU. Changing [placement](performance.md#am4-profile) can affect replies. You can also [profile your workload](performance.md#build-a-local-expert-profile).
- **Cooling pauses.** The [AM4 profile](performance.md#cpu-pacing-with-the-standard-gpu-settings) pauses at 85 °C CPU and resumes below 84 °C once the GPU has cooled. A 90 °C CPU reading stops inference. Monitor temperatures independently.
- **Long prompts.** The default GPU junction pacing target is 79 °C. To reproduce the [full-window tests](performance.md#am4-profile), use `MOEON_JUNCTION_C=84 sh examples/am4-xtx.sh` with the context and cache flags above. This setting controls software pauses. It leaves board power and fan settings alone. The engine allows extra cooling time during large batches and fan startup. Actual sensor readings can exceed the target.

For performance work, follow the [tuning checklist](optimizations.md#between-optimizations) and [repeatable HTTP measurements](performance.md#repeatable-http-measurements).
