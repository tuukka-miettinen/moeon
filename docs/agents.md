# Connecting coding agents

Follow [setup](setup.md), then start `sh examples/am4-xtx.sh --port 8080` on an idle GPU. The first launch maps both checkpoint files and populates pinned host memory. Wait for a successful `curl --fail http://127.0.0.1:8080/health`. Leave `--host` on loopback. For an agent on a different machine use `ssh -N -L 8080:127.0.0.1:8080 user@server`. This server has no API authentication, TLS or tenant isolation.

Read streaming events promptly. A stalled stream has a bounded queue. If 255 events are waiting and another delta arrives, moeon ends that request with an explicit error and keeps the remaining clients running. Check each event for an `error` field before parsing its choices. A length finish reason means the response reached its generation or context limit.

## Pi

If the server has [image input](setup.md#image-input) enabled, set `input` to `["text", "image"]` in the Pi model entry. Leave the text-only setting in place when `/health` reports `"vision": false`. Use the server's `max_ctx` for `contextWindow` if you raise `--context`. Reserve room for tool results and the reply.

For a long session, keep the same server running and [budget enough cache for the history](setup.md#keeping-older-live-kv-pages-in-ram). With `MOEON_CACHE_MIB=16384`, a [v0.1.0 synthetic edit](performance.md#full-window-retrieval-and-edits) reused 1,048,064 positions and returned its first visible text in 615 ms. The cold request took 9 min 29 s. This single API edit used reasoning off, the optional draft head and 8 GiB for KV spill. Pi also sends tool definitions, instructions and tool results. Changing the start of the prompt or compacting the conversation can require a long prefill. Watch `timings.cache_n` and `timings.prompt_n` to see how much work a turn actually reused.

Merge the `providers.moeon` entry in [pi-models.json](../examples/pi-models.json) into your [Pi models configuration](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md), normally `~/.pi/agent/models.json`. Preserve existing providers. Match the context limit to the server's `--context`. The string `local` satisfies clients that expect a key.

For an isolated test with Pi 1.12.0, use a temporary agent directory from the repository root. This gives the model a single read tool and a harmless test file.

```sh
(
  set -eu
  trial=$(mktemp -d)
  mkdir "$trial/agent" "$trial/project"
  cp examples/pi-models.json "$trial/agent/models.json"
  printf '%s\n' 'Verification phrase = NEON-SPRUCE-729' > "$trial/project/verify.txt"
  cd "$trial/project"
  PI_CODING_AGENT_DIR="$trial/agent" pi --provider moeon --model nemochonk \
    --no-session --no-extensions --no-mcp --no-skills --no-themes \
    --no-context-files --no-approve --no-prompt-templates --thinking off \
    --tools read -p 'Use read on verify.txt. Reply only with the verification phrase.'
)
```

Check for a `read` call followed by `NEON-SPRUCE-729`. The model emits a tool request. Pi performs the read and sends the result back in a new request.

## Hermes Agent

Use an isolated [custom endpoint](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/content/en/integrations/providers.md) in Hermes. Select Chat Completions, set the model to `nemochonk` and match the context window. Keep existing fallback plans in your regular profile.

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

In a [second run from the source archive](results/am4-v010-engines.json) at `b31f785`, the same demo returned both expected answers. The first text arrived in 5.49 s for the log and 282 ms for the edit, with the same 16,128 tokens reused. Both demonstrations used a 79 °C target and include cooling.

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

At a 79 °C target, [both six-turn sessions](results/am4-v010-agents.json) passed in 2.05 s without drafting and 2.10 s with the draft head. The [tuned configuration](performance.md#v010-source-preview) at 84 °C took 1.82 s. Each time covers both clients running together.

<a id="two-clients-using-normal-gpu-pacing"></a>

### Earlier checks with two clients

Both clients ran again in isolation with `MOEON_BLOCKING_SYNC=1` on the [standard MXFP4 setup](performance.md#standard-mode-on-the-radeon-rx-7900-xtx). Pi read the fixture and returned its phrase. Hermes chose the ticket function, sent the expected argument and used the result. These are end-to-end checks for each client with one tool.

With the RX 7900 XTX launcher, `MOEON_TOOL_DRAFT=1` enables proposals for argument keys and past values in greedy tool calls. Set it to `0` to disable those proposals. The check covered [the same real clients and 126 simulated turns](performance.md#checking-the-tool-scheduler-with-real-clients) on this build. The median for two simulated agents was 2.26 seconds.

The [separate two-agent simulation](results/agent-workflow.json) exercised 36 turns across three runs. Each run had two clients working at the same time and six turns per client. Both chose the correct tools, sent the right arguments and returned the expected final answers in every run.

| Marker | Time for both clients | Input reused | Target passes |
| ---: | ---: | ---: | ---: |
| 719063 | 3.64 s | 82.3% | 61 |
| 719064 | 3.20 s | 82.3% | 61 |
| 719065 | 3.21 s | 82.3% | 61 |

The median was **3.21 seconds**. The first run used a freshly loaded server. The remaining two reused the same process, with different markers so the initial reads started uncached. Each subsequent run started once the CPU cooled to 54 °C or below. These gaps are outside the measured times. The recorded times include model work and loopback HTTP. Real tool execution would add time.

```sh
for marker in 719063 719064 719065
do
  python3 tools/workflow.py --clients 2 --rows 32 --marker "$marker"
done
```

The loop runs back to back. Run each command separately for the same cooling conditions.

## Protocol

- `GET /health`, `GET /stats`, `GET /status` and `GET /v1/models` are read-only. Stats omit prompt text.
- `POST /v1/chat/completions` takes text messages, OpenAI function tools and [optional inline images](setup.md#image-input) in user or tool messages. Streaming uses server-sent events, a keep-alive every 15 seconds and a terminal `[DONE]`. Set `stream_options.include_usage` for token accounting.
- `tool_choice` supports `auto`, `none`, `required` and a named function. Tools are limited to listed names. Arguments must parse as a JSON object. The caller must enforce argument schemas and approve sensitive actions.
- The default is greedy with reasoning disabled. Supply `reasoning_effort` as `low`, `high` or `max` to enable thinking. Set `max_tokens` or `max_completion_tokens` with room for reasoning and the answer. A capped result reports `finish_reason: length`.
- One scheduler accepts up to eight live sessions. Higher `priority` values between −100 and 100 enter the next free slot first. Each request retains its own sampling state. With [layer scheduling](performance.md#streaming-while-reading-another-prompt), a coding reply can continue during a long prefill. The `suspended` field counts temporarily paused requests, which remain included in `active`. The `interleaved_steps` counter tracks other passes completed during those pauses. The cache matches token histories across requests in the same process. [Intermediate checkpoints](performance.md#checkpoints-inside-prefill) can reuse part of a long prompt even when its last few lines change.
- Sampled generation accepts `temperature`, `top_p`, `top_k`, `min_p` and `seed`. Only one choice per request is supported. Structured response schemas and the Responses API are outside the current scope.

## Checking speculative output

The server can propose continuations from the current conversation and unambiguous portions of a tool name. All proposals go through the target model and normal sampler. To compare with ordinary generation, set `"moeon_speculation": false` on an individual request. Set `MOEON_LOOKUP=0` to disable lookup at server start. Check `speculation` in `/stats` for passes, proposed positions and accepted positions. Run `python3 tools/compare.py` for six controlled comparisons after warming the prompt cache.

To test a complete file rewrite with the [JSON escape lookup](performance.md#rewriting-a-file-through-a-tool), run `python3 tools/edits.py`. It checks a proposed `write_file` call against the expected bytes and compares lookup on and off. The test uses three synthetic read results and never executes a tool.

With [the optional MTP head](setup.md#optional-multi-token-prediction), the server proposes up to two tokens for a lone chat and one token per chat for two active decoders. At three or more decoders the default switches to source lookup alone. As chats finish, the remaining chats can draft again. Set `moeon_mtp_depth` to an integer from 0 to 4 to override this per request. All chats together have up to eight extra verification positions. Set `moeon_lookup` to false to measure neural proposals alone. The server prioritizes fresh prompt rows over speculation. When comparing modes on one live server, switching speculation off disables proposals while the same draft KV remains up to date.

With `MOEON_MTP_ADAPTIVE=1`, a single greedy request can instead propose one to four tokens based on draft confidence. Explicit `moeon_mtp_depth` takes precedence. Sampling requests and multiple active streams keep their usual limits. Check `mtp` and `mtp_adaptive` in `/stats` and compare the choices with [the draft benchmark](performance.md#letting-confidence-set-the-draft-length).

Run `python3 tools/draft.py --depths 0 1 2 3 4 auto` against an idle server with MTP and prompt caching enabled. The test compares the reply and finish reason for each coding prompt. It also checks that enabled depths actually proposed tokens, the verification passes respected the depth limit, and accepted guesses plus target passes account for every token after the cached first one. Add `--cases jobs-32k` for a 32,279-token coding prompt. The benchmark disables source lookup so that the counters measure neural drafting alone.
