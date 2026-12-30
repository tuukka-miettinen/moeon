# Moeon v0.1.0 launch plan

**Proposed release** · A source-only [GitHub pre-release](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository) for Linux users running coding agents on AM4, DDR4 and one RX 7900 XTX. The first milestone is an independent user getting a correct tool call and a fast follow-up on their own machine.

On 30 December 2026 the [public repository](https://github.com/tuukka-miettinen/moeon) had `main` at `a683631` with no tags. The proposed starting point is `88b9664`, 45 commits ahead, with the engine from `4287a64` and version `0.0.1`. Recheck those references before cutting the release.

**Suggested schedule** · Use the first day for the candidate, installation guide and clean build. Reserve the second for hardware checks, a short demo and release review. Publish once the checks below pass. Keep new model families, additional GPU targets, binary packaging and sponsorship outside the first release.

## 1. Freeze a candidate

- [ ] Choose a reviewed commit and use a separate release branch and worktree. Record the full commit ID. Keep ongoing kernel experiments on the development branch. Review the entire outgoing history for private prompts, credentials, local paths, model files, personal expert profiles and build artifacts. Preserve [MIT](../LICENSE) and [Pyroclast attribution](../third_party/Pyroclast-LICENSE).
- [ ] Keep `fast` as the default and document `--prefill accurate` alongside it. The [original fast profile](precision.md#results-on-30-texts) missed the four-text decode KL limit at 0.000508 against 0.0005. Flag the miss wherever quality is summarized. The experimental scaled Q8 correction [passed independent validation](results/am4-scaled-validation.json) in both modes. Include it only after verifying the integrated arithmetic against the evaluated build, checking both profiles and measuring the speed cost. Otherwise keep it for a later release.
- [ ] Set the workspace version to `0.1.0`, update the workspace entries in `Cargo.lock` without unrelated upgrades and align the README, performance overview, CLI and `/health`. Keep historical results labeled by revision. Leave `publish = false` in place. Distribute source on GitHub and let users obtain their own weights.

## 2. Make the first install reproducible

- [ ] Put the supported configuration, download links, build, first visible reply and [Pi and Hermes setup](agents.md) near the top of the README. Give one short text-only path before the optional features. Document Linux x86-64, gfx1100 with 24 GiB VRAM, at least 50 GiB **available** host memory, sensor permissions and the tested Rust, HIP, Clang and LLD versions. Test the stated Rust 1.90 minimum or report the version actually verified.
- [ ] Use the two required files below in one directory. Keep both optional files outside it. Give the exact model variant and model license links. Confirm local files against the pinned upstream checksums before publishing the installation instructions.
- [ ] Start with the [AM4 launcher](../examples/am4-xtx.sh) on loopback. Explain that the server has no authentication. Show a short request with reasoning off and check for visible text, including with no draft head, projector or `MOEON_EXPERT_PROFILE`. Show the 65,536-position default and the separate [long-context configuration](setup.md#keeping-older-live-kv-pages-in-ram).

### Download manifest for the installation guide

The [AtomicChat model folder](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/tree/2d97c7fa3125be8cd9be881d815518bfcdbe8d71/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE) contains the required shards. Optional files are the [Unsloth Q8_0 draft head](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) and [AtomicChat BF16 projector](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/blob/2d97c7fa3125be8cd9be881d815518bfcdbe8d71/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf). The hashes are from upstream file metadata. Local sizes match.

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

For example, the [16K runs at `4287a64`](handoff.md#what-the-latest-build-does) reached 5,220 prefill tok/s from a cool start and 4,357 after sustained use. Both used uncached prompts. Publish both conditions and the raw anonymized timings for the chosen revision. Those 128-token generations contained only reasoning, so use the tool workflow for the public demo.

## 4. Publish and learn

- [ ] Prepare concise release notes, a hardware report template and one short demo. Show one agent asking for a tool while a second processes a long input, followed by a cached edit. Display time to first visible text, reused tokens and correct output. Never use private prompts or credentials.
- [ ] Draft the announcement around **running two coding agents on a Ryzen 5700X, DDR4 and one 7900 XTX**. Keep the scope to the verified NemoChonk quantization. Compare other engines only on matched current versions, model files, hardware, request lengths and cooling conditions. Skip unsupported rankings.
- [ ] After publication is authorized, push only reviewed history, tag the tested commit `v0.1.0` and create the GitHub release draft. Check the tagged source archive, links and notices. Mark it as a preview, publish, and verify an anonymous download. If a serious issue appears, mark the release affected and ship a fixed patch tag without moving the original.
- [ ] Invite testers in the AMD and local inference communities. Ask for CPU, GPU, RAM, distro, ROCm, exact revision, model variant, launch settings and sanitized timings. In week one, aim for three independent installs and one repeat Pi or Hermes user. Prioritize recurring installation and correctness problems for `v0.1.1`.
