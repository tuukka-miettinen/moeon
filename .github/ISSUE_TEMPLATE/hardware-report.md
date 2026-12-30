---
name: AM4 hardware report
about: Report a first install, a performance measurement or a reproducible problem
---

### What happened?

Describe the task, what you expected and what you observed. Mention whether a first reply, a tool call and a cached follow-up worked. For a bug, include the smallest synthetic request that reproduces it.

### Machine and build

- CPU, RAM capacity and speed, GPU, VRAM and other GPU workloads
- Distribution, kernel, HIP or ROCm version, Rust, Clang and LLD
- `target/release/moeon --version`, release or commit ID and build flags
- Model variant, draft head, projector and whether a local expert profile was loaded
- Client and version, launcher or direct command, `precision_profile`, context, batch, slots, cache, KV spill and window

### Optional performance details

Include the launch command with paths redacted. Report the client count, input length, reused tokens, output length, time to first visible text, prefill and decode wall rates, cooling time, junction target and peak temperature. Say whether the machine started cool or was already busy. Give the run count and label any best or median numbers. Report interrupted runs separately. A short report from `python3 tools/demo.py` is useful.

Remove prompts, tool output, private code, hostnames, file paths and credentials before posting. Keep weights, expert profiles, replay binaries and complete logs local.
