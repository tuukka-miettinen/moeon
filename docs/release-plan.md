# Moeon v0.1.0 launch plan

**Local candidate for a source-only [GitHub pre-release](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository).** The first milestone is an independent user getting a correct tool call and a fast follow-up on Linux, AM4, DDR4 and one RX 7900 XTX.

The engine revision is `07cb3e871db065538a1a823d84ef0b96ff1893fe` on `release/v0.1.0`. It includes `f4c1219` for scaled Q8 and the 0.1.0 workspace version. The starting point was `88b9664`, 45 commits ahead of [public main](https://github.com/tuukka-miettinen/moeon) at `a683631` on 30 December 2026. Recheck the remote and tag list before publication.

**Scope.** The accuracy correction is included in v0.1.0. Sustained 16K prefill under thermal pressure is a v0.1.1 performance task. Preserve hardware protections throughout. Leave new model families, additional GPU targets, binary packaging and sponsorship for later.

## 1. Freeze a candidate

- [x] Isolate the source on the release branch. Review the outgoing history for private prompts, credentials, local paths, model files, personal expert profiles and build artifacts. Preserve [MIT](../LICENSE) and [Pyroclast attribution](../third_party/Pyroclast-LICENSE). Repeat this review on the final export.
- [x] Verify the integrated `fast` build against [all 24 evaluated captures](results/am4-v010-parity.json) and `accurate` against its existing fixture. The [initial fast profile](precision.md#results-on-30-texts) missed the four-text decode KL limit. [Scaled Q8](precision.md#scaled-q8-in-fast-prefill) passed independent validation. The [paired HTTP measurements](performance.md#v010-source-preview) show the speed cost under the same settings.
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

## 3. Test the exact source users will receive

Use a fresh export of the candidate with a separate build directory. Follow only the public instructions. Run GPU checks individually on an idle card with normal monitoring. Record configuration and results against the candidate commit.

| Check | Evidence to collect before launch |
|---|---|
| Source and build | Run the [workspace checks](handoff.md#before-committing-another-change), build with the locked dependencies and run `devices --check`, `inspect nemochonk` and the [long smoke test](setup.md#build-and-verify). Verify `moeon --version` and `/health`. |
| Numerical behavior | Run the [quick comparison](optimizations.md#between-optimizations) against the trusted fixture for **each** profile with identical settings. Investigate any changed logit, choice or draft proposal. Use the [numerical correction rules](precision.md#accuracy-requirements) for intentional arithmetic changes. |
| Coding agents | Run isolated Pi and Hermes tool calls, [six-turn workflows](agents.md#client-and-workflow-checks) and [file edits](../tools/edits.py). Check tool arguments, exact edits and visible final answers. |
| Concurrent work | Run [mixed draft checks](../tools/draft_batch.py) at 2, 4 and 8 clients. Check for cross-request leakage, incorrect rollback and stalls when a long append overlaps a short coding reply. |
| Optional features | Check [picture identity and reuse](../tools/vision.py), [spilled versus resident KV](../examples/spill.rs) and a cached edit with retrieval. For a million-token launch claim, repeat the [full-window edit procedure](handoff.md#million-token-sessions-images-and-concurrency) on the candidate. Otherwise label the earlier result by revision. |
| Performance and thermals | Repeat the [three-round HTTP replay](handoff.md#reproduce-the-baseline) and a six-round run with the final three rounds reported separately. Use fresh prompts in both. Measure cached edits, visible latency and aggregate throughput separately. Record cooling, peak temperatures, memory and swap growth. Run first with public defaults. Label tuned runs including MTP, expert profile, power limit and temperature targets separately. |

**Hold the release** for a broken clean install, incorrect tool output, cache corruption, unexplained numerical regression, unsafe thermal behavior or memory exhaustion on the documented path. Fix or narrow an unverified optional feature claim. The 5,000 prefill and 160 decode tok/s targets remain development goals. Report measured wall rates first.

The [16K runs at `4287a64`](handoff.md#before-scaled-q8-at-4287a64) reached 5,220 prefill tok/s from a cool start and 4,357 after sustained use. These are historical results from before scaled Q8. The 128-token generations contained only reasoning. Use the [two-client demo](../tools/demo.py) to measure visible answers and cache reuse.

## 4. Publish and learn

- [x] Prepare [release notes](../CHANGELOG.md), a [hardware report template](../.github/ISSUE_TEMPLATE/hardware-report.md) and a [short demo](../tools/demo.py). Use synthetic tool results and expose time to first visible text, reused tokens and output checks.
- [x] Draft the announcement below. Avoid cross-engine rankings without matched model files, current versions, hardware, request lengths and cooling conditions.
- [ ] After publication is authorized, push only reviewed history, tag the tested commit `v0.1.0` and create the GitHub release draft. Check the tagged source archive, links and notices. Mark it as a preview, publish, and verify an anonymous download. If a serious issue appears, mark the release affected and ship a fixed patch tag without moving the original.
- [ ] Invite testers in the AMD and local inference communities. Ask for CPU, GPU, RAM, distro, ROCm, exact revision, model variant, launch settings and sanitized timings. In week one, aim for three independent installs and one repeat Pi or Hermes user. Prioritize recurring installation and correctness problems for `v0.1.1`.

### Draft announcement

**Running two coding agents on a Ryzen 7 5700X, DDR4 and one Radeon RX 7900 XTX**

Moeon v0.1.0 is a Linux source preview for Pi and Hermes. The GPU and CPU share one local NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE model. Try a tool call during a long prompt with `python3 tools/demo.py`, then check how many tokens the server reuses after an edit.

The [setup guide](setup.md) lists the exact model files, memory needs and tested toolchain. We’d like to hear how the first install, tool call and cached follow-up feel on another AM4 system. Share the [hardware report](../.github/ISSUE_TEMPLATE/hardware-report.md) with synthetic timings. Keep prompts, weights and private code local.
