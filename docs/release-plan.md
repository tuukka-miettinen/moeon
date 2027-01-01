# Moeon v0.1.0 launch plan

This document records the source preview. For the current release, see the [changelog](../CHANGELOG.md) and [setup guide](setup.md).

**Source-only candidate for a [GitHub pre-release](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository).** The first milestone is an independent user getting a correct tool call and a fast follow-up on Linux, AM4, DDR4 and one RX 7900 XTX.

The [v0.1.0 source review](https://github.com/tuukka-miettinen/moeon/commit/0dc54c1) covered the preview. The final engine changes added [per-conversation attention filtering](performance.md#mixed-long-context-edits) in `9205c23` and [opt-in adaptive pacing](handoff.md#adaptive-thermal-pacing) in `1e531dd`. The [archived comparison](performance.md#engine-comparison-on-am4) used the earlier `538b625` build.

**Scope.** v0.1.0 includes the accuracy correction, mixed long-context search and [built-in thermal management](setup.md#thermal-management). [Adaptive thermal pacing](handoff.md#adaptive-thermal-pacing) is experimental and opt-in. The v0.1.1 roadmap includes sustained prefill tuning. Preserve hardware protections throughout. Leave new model families, additional GPU targets, binary packaging and sponsorship for later.

## 1. Freeze a candidate

- [x] Isolate the source on the release branch. Review the outgoing history for private prompts, credentials, local paths, model files, personal expert profiles and build artifacts. Preserve [MIT](../LICENSE) and [Pyroclast attribution](../third_party/Pyroclast-LICENSE). Repeat this review on the final export.
- [x] Verify the default Moeon profile against [all 24 evaluated captures](results/am4-v010-parity.json) and Moeon (increased precision) against its existing fixture. The [original default profile](precision.md#results-on-30-texts) missed the four-text decode KL limit. [Scaled Q8](precision.md#scaled-q8-in-the-default-profile) passed independent validation. The [paired HTTP measurements](performance.md#v010-source-preview) show the speed cost under the same settings.
- [x] Set all seven packages to `0.1.0`. Keep external dependencies locked and `publish = false`. Use the source archive for distribution and let users obtain their own weights.

## 2. Make the first install reproducible

- [x] Document the [supported configuration and tested tools](setup.md#requirements), [first text-only reply](../README.md#quick-start) and [Pi and Hermes setup](agents.md).
- [x] Verify all four local files against pinned upstream SHA-256 values. Document the [model license and downloads](setup.md#get-the-model). Put the two required shards in their own directory.
- [x] Run the [AM4 launcher](../examples/am4-xtx.sh) with the public defaults. On the candidate, `/health` returned version `0.1.0`, `fast`, 65,536 positions and vision disabled. The [first request](setup.md#start-the-server) returned `4` with reasoning off and no draft head, projector or expert profile.

### Download manifest for the installation guide

The [AtomicChat model folder](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/tree/2d97c7fa3125be8cd9be881d815518bfcdbe8d71/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE) contains the required shards. Optional files are the [Unsloth Q8_0 draft head](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) and [AtomicChat BF16 projector](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/blob/2d97c7fa3125be8cd9be881d815518bfcdbe8d71/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf). Local sizes and SHA-256 values matched the upstream metadata.

| File in the order above | Bytes | SHA-256 |
|---|---:|---|
| Required shard 00001 | 31,282,506,496 | `441b004ff6e5328db1e96e561967085d06043338391ebaa0b91dd22cef79e1ac` |
| Required shard 00002 | 22,100,037,408 | `57efcb8a617e011dea170b66481a59222ea9c9b9684889189ce4c96bfe5a2185` |
| Optional MTP | 3,530,492,736 | `634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce` |
| Optional vision | 3,375,478,720 | `89b57b7d5c2a9b0085b7ea87cef42567d34dcf51c0918cce0d7f29bcd18fc4fd` |

## 3. Verify the candidate

The original checks used `07cb3e8` and [a fresh archive of `0f7fe4e`](results/am4-v010-release.json) in separate build directories. The current [pacing defaults](setup.md#thermal-management) have a separate replay on `d3e2cc0`. Run GPU checks individually and leave the independent guards in place.

| Check | Candidate evidence |
|---|---|
| Source and build | Rust 1.90.0 and 1.99.1 built the locked source with identical AMDGPU instruction bytes. Formatting, Clippy, workspace, precision, FP32, CPU-only, tokenizer and Python tests passed. The CLI and health endpoint reported 0.1.0. [Device, model and long smoke checks](setup.md#build-and-verify) passed on the text-only build, including retrieval at 2,425 tokens. |
| Numerical behavior | [All 24 captures](results/am4-v010-parity.json) and 9,216 rows of per-position metrics matched the evaluated correction exactly. The [FP64 thresholds](precision.md#scaled-q8-in-the-default-profile) passed for prefill and decode. Both Moeon profiles passed the two-client workflow. Each clean-build replay matched 12,845,056 FP32 logits, three greedy choices and 30 draft proposals against its own fixture. |
| Coding agents | [Pi and Hermes](agents.md#client-and-workflow-checks) passed isolated tool calls. The [coding checks](results/am4-v010-agents.json) passed both six-turn sessions and all six exact file edits. The clients used synthetic fixtures. |
| Concurrent work | All 28 replies and finish reasons in the [2, 4 and 8-client checks](results/am4-v010-agents.json) matched solo depth-zero replies. Run the exact-hit test on a fresh server. An earlier two-client trial after a long prompt missed the cache prerequisite. A 32,768-token prompt overlapped a short reply with first text in 210 ms. |
| Vision | The [BF16 projector](results/am4-v010-release.json) passed picture identity, a maximum-size grid and concurrent text checks. Both image repeats after a 32K log restored 32,852 positions. |
| KV and interleaving | The expanded [RAM-backed KV check](../examples/spill.rs) matched 4,456,448 FP32 scores and three proposals against resident pages. [A long append](../examples/interrupt.rs) matched 63,438,848 FP32 scores and three proposals across 239 interruptions. |
| Long context | [One 1,048,320-token retrieval](performance.md#full-window-retrieval-and-edits) took 9 min 29 s cold. The cached edit took 615 ms to first text. Both answers and all four concurrent branches were correct. Draft depths zero, three and automatic returned the same Rust reply. This used the [full-window settings](setup.md#retaining-a-million-token-conversation). |
| Mixed edits | The [per-conversation filter](performance.md#mixed-long-context-edits) matched 28,835,840 FP32 scores and 123 draft IDs across 13 cases per sweep with restored expert placement. Separate GPU-only checks passed 12 cases with RAM-backed KV and 12 with resident KV. |
| Adaptive checkpoints | With `MOEON_ADAPTIVE_PACING=1`, [both profiles](results/am4-mixed-pacing.json) at `1e531dd` matched all 12,845,056 FP32 logits, three greedy choices and 30 draft proposals per profile. Ordered index comparisons passed through 1,048,576 positions. |
| Current thermal defaults | [Three replays on `d3e2cc0`](results/am4-v010-thermal.json) matched all 24 uncached request and reply hashes and four follow-ups. The six-round run recorded 204 ms of cooling with no swap growth. Both text-only coding sessions passed. Each prefill profile matched all 12,845,056 FP32 logits, three greedy choices and 30 draft proposals. |
| Cross-engine checks | The [30 December replay](performance.md#engine-comparison-on-am4) used matching HTTP request bodies with no external cooling pauses. The increased-precision control used a lower GPU pacing target. Both Moeon profiles and Pyroclast passed 12/12 checks. The [llama.cpp template](performance.md#llamacpp-on-vulkan) scored 0/12. The [accuracy comparison](precision.md#engine-comparison-on-am4) uses fixed token histories. |
| Cooling experiment | The [isolated test build](results/am4-v010-unpaced.json) skipped automatic cooling waits and kept emergency stops. The independent guard interrupted one test attempt per profile and two standard increased-precision runs at the default target. Both profiles passed all 12 API checks in the completed runs. Each profile reproduced all 12,845,056 FP32 logits, three greedy choices and 30 draft proposals in its fixture. The release keeps automatic pacing. |

**Hold the release** for a broken clean install, incorrect tool output, cache corruption, unexplained numerical regression, unsafe thermal behavior or memory exhaustion on the documented path. Fix or narrow an unverified optional feature claim. The 5,000 prefill and 160 decode tok/s targets remain development goals. Report measured wall rates first.

The 128-token replay generations contained reasoning only. Use the [two-client check](agents.md#client-and-workflow-checks) to measure visible answers and cache reuse. Keep the [paired Q8 measurements](performance.md#v010-source-preview) separate from the current defaults.

### Prepare a local source archive

From the root of a clean checkout, record the reviewed commit, check the export against the checkout and run the Python tests on the extracted source. Keep `revision` with the archive and checksum. The checksum covers this specific archive. Other services can compress the same source differently.

```sh
set -eu
test -z "$(git status --porcelain)"
out=$(mktemp -d)
rev=$(git rev-parse HEAD)
printf '%s\n' "$rev" > "$out/revision"
git archive --format=tar.gz --prefix=moeon-0.1.0/ --output="$out/moeon-0.1.0.tar.gz" "$rev"
git ls-files -z > "$out/tracked"
xargs -0 sha256sum -- < "$out/tracked" > "$out/files.sha256"
(
  cd "$out"
  sha256sum moeon-0.1.0.tar.gz > moeon-0.1.0.tar.gz.sha256
  sha256sum -c moeon-0.1.0.tar.gz.sha256
  tar -xzf moeon-0.1.0.tar.gz
  cd moeon-0.1.0
  find . -type f -printf '%P\0' | LC_ALL=C sort -z > ../exported
  cmp ../tracked ../exported
  sha256sum --quiet -c ../files.sha256
  test -s LICENSE
  test -s third_party/Pyroclast-LICENSE
  python3 -B -m unittest discover -s tools
)
printf 'Local archive and checksum in %s\n' "$out"
```

- [x] Verify the local archive against the reviewed source. All 212 files matched the checkout, both license notices were present and the internal links resolved. The archive excludes experimental binaries, local logs, model files and expert profiles.
- [x] Recompute the 20 [README speed values](../README.md#speed-on-am4) from the individual rounds. Check all six [accuracy rows](../README.md#numerical-accuracy) against the four-text evaluation and the separate scaled Q8 results against the 12-text evaluation.

Repeat the archive checks after any change to the candidate. Repeat the [build and device checks](setup.md#build-and-verify) if application or build inputs change.

## 4. Publish and learn

- [x] Prepare [release notes](../CHANGELOG.md), a [hardware report template](../.github/ISSUE_TEMPLATE/hardware-report.md) and an [optional local check](../tools/demo.py) for tool calls, time to first visible text and prefix reuse.
- [x] Draft the announcement below. Avoid cross-engine rankings without matched model files, current versions, hardware, request lengths and cooling conditions.
- [ ] After publication is authorized, match the GitHub branch tip to `revision` and confirm that `v0.1.0` is unused. Tag that commit and draft a GitHub pre-release. Attach `moeon-0.1.0.tar.gz` and `moeon-0.1.0.tar.gz.sha256`. Check the tagged source, links and notices. Publish and verify the checksum of an anonymous download. If a serious issue appears, mark the release affected and ship a fixed patch tag without moving the original.
- [ ] Invite testers in the AMD and local inference communities. Ask for CPU, GPU, RAM, distro, ROCm, exact revision, model variant, launch settings and sanitized timings. In week one, aim for three independent installs and one repeat Pi or Hermes user. Prioritize recurring installation and correctness problems for `v0.1.1`.

### Draft announcement

**Running two coding agents on a Ryzen 7 5700X, DDR4 and one Radeon RX 7900 XTX**

Moeon v0.1.0 is a Linux source preview for Pi and Hermes. The GPU and CPU share one local NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE model. Try a tool call during a long prompt with `python3 tools/demo.py`, then check how many tokens the server reuses after an edit.

The [setup guide](setup.md) lists the exact model files, memory needs and tested toolchain. Use the [hardware report](../.github/ISSUE_TEMPLATE/hardware-report.md) to describe the installation and share synthetic timings for a first tool call and cached follow-up on another AM4 system. Keep prompts, weights and private code local.
