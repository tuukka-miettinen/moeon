# Connecting coding agents

Start `moeon serve nemochonk --port 8080` on a free GPU. The first launch maps both checkpoint files and populates pinned host memory. Wait for a successful `curl --fail http://127.0.0.1:8080/health`. Leave `--host` on loopback. For an agent on a different machine use `ssh -N -L 8080:127.0.0.1:8080 user@server`. This server has no API authentication, TLS or tenant isolation.

## Pi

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

Use an isolated [custom endpoint](https://github.com/NousResearch/hermes-agent/blob/main/website/docs/integrations/providers.md) in Hermes. Select Chat Completions, set the model to `nemochonk` and match the context window. Keep existing fallback plans in your regular profile.

```yaml
model:
  default: nemochonk
  provider: custom
  base_url: http://127.0.0.1:8080/v1
  api_key: local
  context_length: 32768
```

For a repeatable API check without any client-side tool execution, run `python3 tools/agents.py --clients 2 --rows 32`. It submits an ordinary file result and an escaped JSON result, checks the tool name, arguments and final answer, and prints JSON timings. Each request uses a synthetic marker. Specify `--marker` to replay the same pair on a fresh process.

## Protocol

- `GET /health`, `GET /stats`, `GET /status` and `GET /v1/models` are read-only. Stats omit prompt text.
- `POST /v1/chat/completions` takes text messages and OpenAI function tools. Streaming uses server-sent events, a keep-alive every 15 seconds and a terminal `[DONE]`. Set `stream_options.include_usage` for token accounting.
- `tool_choice` supports `auto`, `none`, `required` and a named function. Tools are limited to listed names. Arguments must parse as a JSON object. The caller must enforce argument schemas and approve sensitive actions.
- The default is greedy with reasoning disabled. Supply `reasoning_effort` as `low`, `high` or `max` to enable thinking. Set `max_tokens` or `max_completion_tokens` with room for reasoning and the answer. A capped result reports `finish_reason: length`.
- One scheduler accepts up to eight live sessions. Higher `priority` values between −100 and 100 enter the next free slot first. Each request retains its own sampling state. The cache matches token histories across requests in the same process.
- Sampled generation accepts `temperature`, `top_p`, `top_k`, `min_p` and `seed`. Only one choice per request is supported. Image messages, structured response schemas and the Responses API are outside the current scope.

## Checking speculative output

The server can propose continuations from the current conversation and unambiguous portions of a tool name. All proposals go through the target model and normal sampler. To compare with ordinary generation, set `"moeon_speculation": false` on an individual request. Set `MOEON_LOOKUP=0` to disable lookup at server start. Check `speculation` in `/stats` for passes, proposed positions and accepted positions. Run `python3 tools/compare.py` for six controlled comparisons after warming the prompt cache.

With [the optional MTP head](../README.md#optional-multi-token-prediction), the server proposes up to two tokens for a lone chat and one token per chat for two active decoders. At three or more decoders the default switches to source lookup alone. As chats finish, the remaining chats can draft again. Set `moeon_mtp_depth` to an integer from 0 to 4 to override this per request. All chats together have up to eight extra verification positions. Set `moeon_lookup` to false to measure neural proposals alone. The server prioritizes fresh prompt rows over speculation. When comparing modes on one live server, switching speculation off disables proposals while the same draft KV remains up to date.
