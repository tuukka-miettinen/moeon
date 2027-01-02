# Connecting coding agents

Follow [setup](setup.md), then start `sh examples/am4-xtx.sh --port 8080` on an idle GPU. The first launch maps both checkpoint files and populates pinned host memory. Wait for a successful `curl --fail http://127.0.0.1:8080/health`. Leave `--host` on loopback. For an agent on a different machine use `ssh -N -L 8080:127.0.0.1:8080 user@server`. This server has no API authentication, TLS or tenant isolation.

Read streaming events promptly. A stalled stream has a bounded queue. If 255 events are waiting and another delta arrives, Moeon ends that request with an explicit error and keeps the remaining clients running. Check each event for an `error` field before parsing its choices. A length finish reason means the response reached its generation or context limit.

## Recommended setup for a 24/7 Pi and Hermes server

On the tested AM4 machine, run one [AM4 server](setup.md#start-the-server) for both clients. Start with the default Moeon profile, eight slots, a 65,536-token context and 512 MiB of prefix cache. Leave [automatic temperature management](setup.md#thermal-management) enabled. The measurements cover individual requests and repeated bursts. They do not establish 24-hour stability.

- **For faster replies**, load the [Q8_0 draft head](setup.md#optional-multi-token-prediction) and leave [adaptive drafting](#checking-speculative-output) on. Check `mtp` and `mtp_adaptive` in `/stats`.
- **For faster edits**, keep the server running and the start of the conversation stable. Check `timings.cache_n` after a tool call. If long conversations displace one another, [size the cache for the history](setup.md#retaining-a-million-token-conversation) before raising the context limit.
- **For sustained load**, compare `thermal_pause_s` before and after a busy period. Use [the continuous replay](performance.md#repeatable-http-measurements) on an idle server to see how much time this machine spends cooling.

## Pi

If the server has [image input](setup.md#image-input) enabled, set `input` to `["text", "image"]` in the Pi model entry. Leave the text-only setting in place when `/health` reports `"vision": false`. Use the server's `max_ctx` for `contextWindow` if you raise `--context`. Reserve room for tool results and the reply.

Pi can resend screenshots from earlier tool calls on every turn. Moeon automatically fits them into the [shared image budget](setup.md#image-input). If the conversation exceeds the separate 16-image or 16 MiB request limit, turn on **Block images** in Pi's `/settings` to continue with text. Compact the history or start a fresh chat before enabling images again.

For a long session, keep the same server running and [budget enough cache for the history](setup.md#keeping-older-live-kv-pages-in-ram). With `MOEON_CACHE_MIB=16384`, a [v0.1.0 synthetic edit](performance.md#full-window-retrieval-and-edits) reused 1,048,064 positions and returned its first visible text in 615 ms. The cold request took 9 min 29 s. This single API edit used reasoning off, the optional draft head and 8 GiB for KV spill. Pi also sends tool definitions, instructions and tool results. Changing the start of the prompt or compacting the conversation can require a long prefill. Watch `timings.cache_n` and `timings.prompt_n` to see how much work a turn actually reused.

Merge the `providers.moeon` entry in [pi-models.json](../examples/pi-models.json) into your [Pi models configuration](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md), normally `~/.pi/agent/models.json`. Preserve existing providers. Match the context limit to the server's `--context`. The string `local` satisfies clients that expect a key.

Run `pi --offline --list-models nemochonk` to check that the provider and context are visible. For an isolated test with Pi 1.12.0, use a temporary agent directory from the repository root. This gives the model a single read tool and a harmless test file.

```sh
(
  set -eu
  trial=$(mktemp -d)
  mkdir "$trial/agent" "$trial/project"
  cp examples/pi-models.json "$trial/agent/models.json"
  printf '%s\n' 'Verification phrase = NEON-SPRUCE-729' > "$trial/project/verify.txt"
  cd "$trial/project"
  PI_CODING_AGENT_DIR="$trial/agent" pi --offline --provider moeon --model nemochonk \
    --no-session --no-extensions --no-mcp --no-skills --no-themes \
    --no-context-files --no-approve --no-prompt-templates --thinking off \
    --tools read -p 'Use read on verify.txt. Reply only with the verification phrase.'
)
```

Check for a `read` call followed by `NEON-SPRUCE-729`. The model emits a tool request. Pi performs the read and sends the result back in a new request.

## Hermes Agent

In an isolated Hermes profile, configure a [custom endpoint](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/content/en/integrations/providers.md) in Hermes. Select Chat Completions, set the model to `nemochonk` and match the context window. Merge the following `model` settings into the test profile’s `config.yaml`. Keep fallback plans in your regular profile.

[Hermes requires at least 64,000 positions](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/content/en/getting-started/quickstart.mdx). The default server context is 65,536. Requests allocate pages as they grow. The context limit is per conversation and all live conversations share the available VRAM. Check `max_ctx` in `/health` when connecting to an existing server.

```yaml
model:
  default: nemochonk
  provider: custom
  base_url: http://127.0.0.1:8080/v1
  api_key: local
  api_mode: chat_completions
  context_length: 65536
```

When `/health` reports `"vision": true`, add `supports_vision: true` under `model` to send images directly to the local endpoint. The server accepts inline image data. Remote URLs and local paths are rejected.

For a repeatable API check without any client-side tool execution, run `python3 tools/agents.py --clients 2 --rows 32`. It submits an ordinary file result and an escaped JSON result, checks the tool name, arguments and final answer, and prints JSON timings. Each request uses a synthetic marker. Specify `--marker` to replay the same pair on a fresh process.

## Client and workflow checks

Run `python3 tools/demo.py` from the source directory with an otherwise idle server. One client searches a 16,360-token synthetic build log. A second client asks for a file while that log is being processed, receives simulated contents and must return the expected value. The first client changes just the final question. The script checks the new answer and requires a cache hit near the end of the log. It never executes a tool.

`read_file_ms` measures time to the streamed tool call. `tool_answer_first_text_ms` starts when the tool result goes back to the server. `tool_answer_before_log` reports whether the short exchange finished before the log reply. Check `edit_reused` and `edit_first_text_ms` for the follow-up. Every run uses a new log marker unless you set `--marker`.

In [one run at `07cb3e8`](results/am4-v010-agents.json) with [text-only serving](setup.md#start-the-server) and `--marker 371213`, the tool call arrived in 704 ms. After the simulated read, the first answer text took 373 ms and the short client finished before the long one. The log returned `945501` with first text at 5.02 s. The edit reused 16,128 tokens, evaluated 234 new tokens and returned `PASS-945501` with first text at 274 ms.

In a [second run from the source archive](results/am4-v010-engines.json) at `b31f785`, the same demo returned both expected answers. The first text arrived in 5.49 s for the log and 282 ms for the edit, with the same 16,128 tokens reused. Both runs used the earlier cooling settings and include time spent cooling.

The [v0.1.0 client tests](results/am4-v010-agents.json) used isolated client profiles and local fixtures. Pi 1.12.0 read the test file and returned its phrase. Hermes Agent 1.1.1 had one registered function and the 65,536-token configuration above. Both Hermes profiles called the function exactly once with the expected ticket and returned the right phrase.

| Hermes profile | Tool access | API calls |
|---|---|---:|
| Default | The client exposed `tool_search`, `tool_describe` and `tool_call` | 3 |
| `tools.tool_search.enabled` set to `"off"` | The agent could call the function directly | 2 |

These checks cover one tool per client. Other versions, plugins and full tool catalogs need separate validation. In an [earlier vision check](results/am4-vision-spill.json), Pi used its read tool on a PNG and Hermes received a different inline PNG. Both returned the exact labels.

Run the six-turn check against an idle local server.

```sh
python3 tools/workflow.py --clients 2 --rows 32 --marker 719063
```

The two simulated agents read a Python fixture, make an edit, receive a failing test, apply the suggested fix, run the test again and report a code. One uses plain tool output, the other uses JSON strings. The client checks every function name, argument and final answer. It never writes a project file or executes a command. By default the model chooses the tool. Use `--named` to constrain each call, or `--target-only` for direct decoding. Use separate fresh processes with the same marker for comparisons.

[Both six-turn sessions](results/am4-v010-agents.json) passed in 2.05 s together without a draft head and 2.10 s with one. Those tests used the earlier pacing defaults. Real tool execution adds time.

### NemoChonk tool use on AM4

[Paired measurements](results/am4-nemochonk-tool-loops.json) compare [`6df6385`](https://github.com/tuukka-miettinen/moeon/commit/6df63853c740718f7e4e9024bd425f314c88cd94) with the [tool optimizations in `78cb9e8`](https://github.com/tuukka-miettinen/moeon/commit/78cb9e8b7e56cf5abed1facaf8a7115ece67dc6c), before the additional GPU changes in v0.4.0. The updated server predicts more of a file edit, saves checkpoints where prompts diverge and retains more expert weights during short follow-ups. Both builds used the Uncensored MXFP4_MOE model, Q8_0 draft head and fast profile on a Ryzen 7 5700X and RX 7900 XTX. Times include cooling at the [service defaults](setup.md#thermal-management) of 86 °C for large prefills and 90 °C for decode.

| Task | `6df6385` | Updated | Time change |
| --- | ---: | ---: | ---: |
| Pi, three edits, four images and recall | 5.52 s | 4.79 s | -13.2% |
| Pi, three edits again with a warm cache | 2.65 s | 2.24 s | -15.5% |
| 32 simulated file edits | 34.31 s | 29.79 s | -13.2% |
| 48 short follow-ups, mean | 308 ms | 251 ms | -18.5% |
| 14 six-turn sessions | 15.98 s | 14.77 s | -7.6% |
| Five changes after a 147,456-token prompt | 12.14 s | 7.04 s | -42.0% |

Pi 1.12.0 read and edited three temporary files, identified four colors and recalled the third. The first two rows show medians across 3 pairs of runs. Timing includes local tool execution and excludes server and client startup. The other rows use one paired run each. The Pi and long-history servers loaded the vision projector and used an 8 GiB prefix cache. The long-history row times just the revisions. The initial retrieval took 40.2 s before and 41.0 s after.

Both builds produced the intended file contents in all 32 simulated edits. The target needed 1,233 passes before and 942 after. Drafting helps most when the file contents are already in the prompt. In a separate replay of the [standard benchmark](performance.md#nemochonk-in-v030), all five throughput figures changed by less than 1%.

To test a two-change edit on a warm prompt, run `python3 tools/edits.py --cases replacements --rounds 3 --pause 0.6`. For a tool call with `oldText` and `newText`, budget output tokens for both copies. Two larger edits in a separate test reached the 512-token cap on both builds and needed 789 and 1,093 tokens to finish.

## Protocol

- `GET /health`, `GET /stats`, `GET /status` and `GET /v1/models` are read-only. Stats omit prompt text.
- `POST /v1/chat/completions` takes text messages, function tools and [optional inline images](setup.md#image-input) in user or tool messages. Use model `nemochonk` and one choice per request. Structured response schemas and the Responses API are outside the current scope.
- For streaming, set `stream` to true. The server sends server-sent events, a keep-alive every 15 seconds and a terminal `[DONE]`. Read `delta.content` for visible text, `delta.reasoning_content` for reasoning and `delta.tool_calls` for tools. The final event with a finish reason includes [timings](setup.md#reading-request-timings). Set `stream_options.include_usage` for token counts.
- `tool_choice` supports `auto`, `none`, `required` and a named function. Tools are limited to listed names. Set `parallel_tool_calls` to false to request one call at a time. Arguments must parse as a JSON object. The client must enforce schemas and approve sensitive actions.

### Reasoning and output limits

Generation is greedy with reasoning off by default. Sampling accepts `temperature`, `top_p`, `top_k`, `min_p` and `seed`. Set `reasoning_effort` to `low`, `high` or `max` to enable reasoning. Moeon maps `minimal` and `medium` to `low`. Both `none` and `off` disable it.

Allow room for reasoning and the answer. `max_completion_tokens` takes precedence over `max_tokens`. Without either field the cap is 8,192 tokens or the remaining context, whichever is smaller. A reply that runs out of space reports `finish_reason: length`. A short cap can leave no visible text.

### Concurrent requests

The scheduler has eight slots by default. Use `--slots` to select one to eight, up to the batch size. Waiting requests with higher `priority` enter the next free slot first. Priorities range from −100 to 100. If the admission queue is full the server returns HTTP 429.

With [layer scheduling](design.md#from-a-request-to-a-token), a coding reply can continue during a long prefill. In `/stats`, `suspended` counts paused requests, which remain included in `active`. The `interleaved_steps` counter tracks other passes completed during those pauses. [Prefix checkpoints](setup.md#retaining-a-million-token-conversation) let the next turn reuse part of a long prompt even when its last few lines change.

## Checking speculative output

The server can copy matching spans from the conversation, suggest unambiguous tool names and use an optional [Q8_0 draft head](setup.md#optional-multi-token-prediction) when lookup has no match. The target model verifies proposals with the request’s sampler and constraints. Only the client executes tools.

The [AM4 launcher](../examples/am4-xtx.sh) enables adaptive drafting and tool argument lookup. With the draft head loaded, check `mtp` and `mtp_adaptive` in `/stats`.

| Active decoders | Automatic neural drafting on AM4 |
|---|---|
| One greedy request or one sampled request with an explicit `seed` | Up to four tokens according to draft confidence |
| One sampled request without a `seed` | Up to two tokens |
| Two requests | Up to one token per decoder |
| Three or more requests | Source lookup only until fewer decoders remain |

These limits apply to **neural** guesses. Lookup can propose more tokens. All chats together have up to eight extra verification positions. The server prioritizes fresh prompt rows. Without `MOEON_MTP_ADAPTIVE=1` the single-decoder limit defaults to two.

When sampling with an explicit `seed`, the target model draws each output token using the request’s sampling settings. At the first disagreement, it keeps its own draw and discards the remaining guesses. Set `"moeon_mtp_depth": 2` to restore the previous limit for that request.

An explicit seed selects GPU-only experts for repeatable sampling when `temperature` is positive and `top_k` differs from 1. Greedy requests (`temperature` of 0 or `top_k` of 1) can use CPU experts even with a seed. Changing draft length can change the CPU/GPU split and small rounding differences can change a reply. Unseeded, non-greedy requests keep the two-token limit for automatic neural drafting. [Compare the measured rates](performance.md#adaptive-drafting-for-sampled-replies).

| Per-request option | Effect |
|---|---|
| `"moeon_speculation": false` | Turn off both kinds of proposals. A loaded draft head still updates its KV state. |
| `"moeon_mtp_depth": 0` | Turn off neural proposals and keep lookup available. |
| `"moeon_mtp_depth": 1` through `4` | Set a fixed maximum neural depth, subject to the batch budget. |
| `"moeon_lookup": false` | Disable copying and tool suggestions to isolate neural proposals. |

For a read followed by an edit, the AM4 launcher can suggest a recently used path, required JSON keys and unchanged lines from the file. The key suggestions cover one level of arrays of objects, including Pi’s [batch edits](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/src/core/tools/edit.ts). For `oldText` and `newText` pairs the decoder can also suggest the unchanged start of a line. The target checks every suggestion. The server searches only the current request, including earlier tool results and fenced code in user messages. This works best with greedy decoding or an explicit seed and automatic draft depth. For a first greedy call without a prior tool result or source text, the server suggests just the first key. Unseeded hybrid sampling keeps its existing proposal schedule.

Set `MOEON_TOOL_DRAFT=0` at launch to disable suggestions for argument keys and past values. Set `MOEON_LOOKUP=0` to disable lookup for all requests.

### Verify drafting

Use a fresh server with the draft head and prefix caching for the mixed-client test. Run the other checks on an idle server.

```sh
python3 tools/draft_batch.py --clients 4
python3 tools/draft.py --depths 0 1 2 3 4 auto
python3 tools/draft.py --depths 0 2 auto --temperature 0.7 --seed 17
python3 tools/compare.py
python3 tools/edits.py
python3 tools/edits.py --cases replacements
```

- `draft_batch.py` compares each concurrent reply and finish reason with its solo result, and checks proposal counts across requests. The [v0.1.0 checks](results/am4-v010-agents.json) matched all 28 replies across bursts of two, four and eight clients.
- `draft.py` disables lookup and checks the reply, finish reason, depth limit and proposal counts. Omit `--seed` when testing sampled replies with CPU experts enabled. After the cached first token, target passes plus accepted guesses must equal the remaining output length. Add `--cases jobs-32k` for a 32,279-token coding prompt.
- `compare.py` tests ordinary and speculative generation on six examples. `edits.py` checks the exact bytes of three synthetic file rewrites with lookup on and off. Use `--cases replacements` to verify a single edit call that changes two lines using an array of `oldText` and `newText` pairs. Neither script executes a tool.

Use `timings.speculation.mtp_proposed` and `timings.speculation.mtp_accepted` for neural guesses alone. In `/stats` a verification batch shared by several clients counts as one pass.
