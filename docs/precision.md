# Checking inference accuracy

**Numerical accuracy** asks how closely the engine evaluates the weights stored in the model. **Compatibility** asks whether two implementations pick the same token. A close race between two tokens can change the winner even when the distributions are almost identical.

The [AM4 engine comparison](#engine-comparison-on-am4) uses the same two NemoChonk MXFP4_MOE GGUF shards for every engine. The independent CPU calculation expands the stored weights to FP64 in blocks and keeps the recurrent state, attention and expert routing in FP64. Increasing arithmetic precision cannot recover information lost when the checkpoint was quantized. The llama.cpp labels FP16 and FP32 describe its key and value cache.

For release results, see the [four-text engine comparison](#engine-comparison-on-am4) and the [12 independent texts](#scaled-q8-in-the-default-profile). For development, start with the [bitwise replay](#quick-check-for-performance-changes) or [capture a fixed history](#replaying-a-text).

## Accuracy requirements

The [accuracy rule](../README.md#accuracy-first) applies independently to [each Moeon prefill profile](setup.md#choosing-a-prefill-profile). The separate FP32 build is for verification. Compare the same quantized weights, token histories and scored positions. Apply the NemoChonk MXFP4 limits before rounding, separately for decode and prefill on each fixed set. Validate other models and quantizations independently.

| Metric | Required | Goal |
| --- | ---: | ---: |
| Top-1 agreement with FP64 | ≥ 99% | ≥ 99.5% |
| Mean KL(FP64 ‖ Moeon) | ≤ 0.0005 nats | ≤ 0.0001 nats |
| [Paired loss change](#loss-limit-for-numerical-corrections) for a numerical correction | ≤ +0.002 nats/token | ≤ 0 |
| Changed logit bits, greedy choices or proposals from an optimization | 0 | 0 |

For speed changes, [replay both builds](optimizations.md#between-optimizations) on the same hardware with identical profiles, inputs, settings, expert placement and starting state. Repeat affected end-to-end checks. Reject any optimization that changes the output within a profile.

For numerical corrections, require independent evidence of better accuracy. Measure the cost across context lengths and batch sizes. Never tune for specific prompts, tokens or expected answers. Publish the quantization, settings, sample sizes, uncertainty, regressions and missed thresholds alongside reproducible results.

## Engine comparison on AM4

The comparison between Moeon v0.1.0 and the other engines uses the [original four texts and frozen token IDs](#inputs-and-execution). This set was used during development. The [12-text test of scaled Q8](#scaled-q8-in-the-default-profile) uses different documents and does not include other engines.

Each mode scored the final 384 positions of each text. Prefill submitted all inputs together. Decode submitted the prefix together, then fed each remaining token from the text one at a time. Every engine saw the same history even after a disagreement. No engine sampled or drafted tokens.

| Engine | Prefill matches | Prefill KL ± SE | Decode matches | Decode KL ± SE |
| --- | ---: | ---: | ---: | ---: |
| Moeon | 1,528/1,536 | 0.000288 ± 0.000023 | 1,531/1,536 | 0.000227 ± 0.000020 |
| Moeon (increased precision) | 1,535/1,536 | 0.000008 ± 0.000001 | 1,536/1,536 | 0.000057 ± 0.000013 |
| Pyroclast 0.6.3 | 1,527/1,536 | 0.000524 ± 0.000119 | 1,524/1,536 | 0.000448 ± 0.000055 |
| llama.cpp Vulkan, FP16 KV | 1,505/1,536 | 0.001621 ± 0.000126 | 1,517/1,536 | 0.000970 ± 0.000078 |
| llama.cpp CPU, FP16 KV | 1,519/1,536 | 0.001249 ± 0.000083 | 1,511/1,536 | 0.001249 ± 0.000090 |
| llama.cpp CPU, FP32 KV | 1,518/1,536 | 0.001513 ± 0.000198 | 1,508/1,536 | 0.001292 ± 0.000099 |

Matches count the positions where the most likely token agreed with the independent CPU calculation on the quantized weights. KL(FP64 ‖ engine) measures the difference across all 262,144 next-token probabilities, in nats. The ± values give descriptive standard errors over positions. Nearby predictions share context. A one-position change moves the reported agreement by 0.065 percentage points.

Moeon and Pyroclast chose different tokens nine times in prefill and 13 times in decode. FP64 agreed with Moeon on five and ten of those positions, respectively. It agreed with Pyroclast on the other four and three. Moeon had lower mean KL on all four texts for prefill and three for decode. The paired change in loss on the observed next tokens was −0.000346 ± 0.001093 nats in prefill and +0.000459 ± 0.000983 in decode. Both differences are smaller than one standard error.

Moeon and llama.cpp Vulkan differed on 31 prefill choices and 20 decode choices. FP64 agreed with Moeon on 27 and 17 of those disagreements. With FP16 KV on the CPU, llama.cpp matched FP64 more often in prefill and less often in decode than on Vulkan. The backend, expert placement and microbatch size all differed between these runs. Changing only the CPU cache format to FP32 did not improve overall agreement on this sample.

The [full results](results/am4-v010-fidelity.json) include 16 fresh runs of `precision capture` from `07cb3e8` with `--hot 166 --batch 16384`, a local expert profile and the Q8_0 head loaded. The [llama.cpp b13762 Vulkan captures](#comparing-with-llamacpp-on-vulkan) used the same library builds and expert placement as the timing run. After hash verification of the [archived FP64, Pyroclast and llama.cpp CPU scores](results/am4-precision.json), the same [comparator](#comparing-captures) rescored all six configurations. The [HTTP speed comparison](performance.md#engine-comparison-on-am4) uses different requests and settings.

### Inputs and execution

Use the beginning of each file at commit `6909c4a` with a single BOS token. Both tokenizers agreed on every text token in the files. Each row of the table starts a new conversation. The final ID supplies a label only.

| Source | Unscored inputs | Inputs consumed | IDs including final label |
| --- | ---: | ---: | ---: |
| `tools/workflow.py` | 640 | 1,024 | 1,025 |
| `docs/agents.md` | 1,408 | 1,792 | 1,793 |
| `crates/moeon-core/src/gguf.rs` | 2,688 | 3,072 | 3,073 |
| `docs/results/am4-pyroclast-063.json` | 3,712 | 4,096 | 4,097 |

All score comparisons ran without speculation on a Ryzen 7 5700X with 96 GiB DDR4-3200 and an RX 7900 XTX.

- **Moeon** used the v0.1.0 arithmetic at `07cb3e8`. The accuracy run used `--hot 166` and the HTTP tests used `--hot 174`. Placement and the batch shape can affect scores.
- **Pyroclast 0.6.3** used its `logits` command with eight slots, eight threads, 4,891 permanent experts, a 65,536-token context, a 16,384-token chunk and ordinary host pages. It issued a SharedSignalPool warning during shutdown. All eight captures had the expected length and finite scores.
- **llama.cpp b13762** ran on the Haswell CPU backend with eight threads, Flash Attention, weight repacking disabled, context 8,192, batch 4,096 and microbatch 512. The logs confirmed the requested cache types. Prefill used a single submission, split internally into microbatches.
- **FP64** used a separate GGUF reader and double-precision CPU math, with one OpenBLAS thread per worker. Only the saved vocabulary scores were rounded to FP32.

The [Vulkan procedure](#comparing-with-llamacpp-on-vulkan) records the GPU settings for llama.cpp. The [original study](https://github.com/tuukka-miettinen/moeon/blob/538b6256d1f5192a5bbe249af530f9d2b01407f6/docs/precision.md#four-fixed-texts-on-am4) includes repeatability and attention tie checks.

## Serving profiles and validation

<a id="scaled-q8-in-fast-prefill"></a>

### Scaled Q8 in the default profile

By default, Moeon v0.1.0 uses [scaled Q8](../crates/moeon-hip/kernels/levels.h) on GDP and MQA output and the projections into and out of the routed expert bottleneck. This applies to tiled batches of at least 320 rows in layers 0–15. Each signed Q8 level fits in FP16 exactly. The GPU splits the activation into an FP16 value and an FP16 residual, accumulates both products for 32 levels in FP32, then applies the stored scale with an FP32 fused multiply-add. The one-token decode kernels stay the same. Their starting state depends on the prompt, so their outputs can still change.

Commit `18d46c7` fixed the [12 independent texts](results/am4-scaled-validation-inputs.json) before scoring began. Each mode used 384 labeled positions per text, the same history for each engine and a fresh process for each text. The baseline used the default profile at `223035d`. The [full evaluation](results/am4-scaled-validation.json) passed `compare --check-accuracy --independent` in both modes.

| Mode | Baseline top-1 | Scaled Q8 top-1 | Baseline KL | Scaled Q8 KL ± SE | Paired loss change ± SE | Loss upper bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill | 4,570 | 4,581/4,608 (99.41%) | 0.000295 | 0.000221 ± 0.000013 | +0.000261 ± 0.000579 | +0.001419 |
| Decode | 4,579 | 4,584/4,608 (99.48%) | 0.000297 | 0.000193 ± 0.000010 | −0.000135 ± 0.000572 | +0.001009 |

KL is in nats with standard errors by position. Loss is in nats per observed token with standard errors by document. Mean KL fell on 9 of 12 texts in each mode. The estimated prefill loss rose slightly, and both document means plus two standard errors stayed below +0.002. These checks measure numerical agreement with FP64 on the stored weights. They do not predict the success rate on a coding task.

The v0.1.0 arithmetic at `07cb3e8` reproduced the evaluated Q8 build exactly in a [full-vocabulary replay](results/am4-v010-parity.json). The replay checked all 2,415,919,104 FP32 logits across the two modes and reran the independent comparison against the same CPU references. The 9,216 rows of per-position metrics matched the original validation byte for byte. This verifies the integration on the frozen inputs. It does not add a new independent sample.

### Results on 30 texts

The [six development groups](results/am4-scaled-development.json) cover 11,520 positions per mode. The original default profile **missed the decode KL limit on the four-text cross-check** at 0.000508 against 0.0005. Scaled Q8 brought that group to 0.000361. Those texts differ from the original four in the [engine comparison](#engine-comparison-on-am4). All six groups passed the top-1, mean KL and mean loss limits. Some small groups exceeded the loss margin after adding two standard errors. That uncertainty motivated the independent test above.

| Arithmetic | Prefill top-1 matches | Decode top-1 matches | Prefill mean KL | Decode mean KL |
| --- | ---: | ---: | ---: | ---: |
| Moeon before scaled Q8 | 11,451 | 11,453 | 0.000356 | 0.000339 |
| Moeon with scaled Q8 | 11,454 | 11,464 | 0.000304 | 0.000270 |
| Moeon (increased precision) | 11,503 | 11,498 | 0.0000422 | 0.0000705 |

The [increased-precision evaluation](results/am4-77b46d1-accuracy.json) at `77b46d1` used the same six groups. It met the top-1 and KL limits on each group. Its [four-text loss finding](#checking-the-loss-increase) prompted a separate follow-up. Every text in that study counts as development data for scaled Q8. See the [original per-group tables and input revisions](https://github.com/tuukka-miettinen/moeon/blob/538b6256d1f5192a5bbe249af530f9d2b01407f6/docs/precision.md#results-on-30-texts) for reproducibility.

### Loss limit for numerical corrections

The project allows at most **+0.002 nats per observed token** for a deliberate numerical correction. This is an engineering choice. It caps the relative increase in perplexity at about 0.2% (`exp(0.002) − 1`). The goal remains zero increase. Use the same stored model weights and fixed token histories throughout. A [speed change](#quick-check-for-performance-changes) still requires bit-for-bit equality, even if a changed result would be inside this limit.

1. Before testing, fix the baseline, evaluation sets, a separate validation set, lengths, labels and settings. Select the candidate before scoring the validation texts. Keep those texts separate from development and do not keep sampling until a result passes.
2. Compare candidate and baseline loss on each actual next token. A positive difference means worse prediction. For every set, in **each** of prefill and decode, require the mean paired difference across labels to be at most +0.002. Apply all limits before rounding. Keep the 99% FP64 top-1 and 0.0005 KL requirements, and require independent evidence that the numerical correction improves accuracy.
3. On the independent set, first compute a mean paired difference for each document. Give the documents equal weight. Require the average of these means **plus twice their standard error** to be at most +0.002 as well. If the uncertainty is too large, the evidence is insufficient. Report the observed effect and its uncertainty even when the increase fits the margin.

The standard error in step 3 is the sample standard deviation of document means divided by the square root of the number of documents. This accounts for tokens in a text sharing context. The two-SE check is a conservative screening rule with no guaranteed confidence level. Use a diverse sample and report sensitivity to the choice of documents. The tool needs at least two distinct labeled texts to estimate variation. It cannot tell whether texts were held out. See [the comparison commands](#comparing-captures).

### Checking the loss increase

This earlier experiment compared `77b46d1`, now available as Moeon (increased precision), with `aa3a5ea`. Its follow-up and the [independent validation of scaled Q8](#scaled-q8-in-the-default-profile) each contain 12 texts. They use different inputs and baselines.

All four held-out texts showed higher next-token loss in both modes. Decode loss rose by **+0.001635** nats per token and prefill loss by **+0.001700**. Both increases exceed two standard errors over positions and over 64-position blocks. Treating whole texts as observations, the 95% interval excludes zero in decode and includes it in prefill.

On those same texts, the old build also predicted the observed tokens better than the FP64 calculation. In decode the earlier build's loss was −0.001515 nats per token relative to FP64. The new build's was +0.000120. In prefill those figures were −0.001594 and +0.000107. Closer agreement with FP64 can thus mean higher loss on particular texts.

The follow-up kept the arithmetic fixed and used 12 more texts selected before scoring. Each original input length has three new texts of the same kind. The follow-up tests whether the increase repeats. The check flagged increases of at least two standard errors for any of three units of analysis (individual positions, consecutive 64-position blocks within texts or whole texts). The last column gives 95% t intervals on the document means with three or eleven degrees of freedom. These are pointwise intervals and the documents may share subject matter.

| Texts | Mode | Change in loss | SE by position | SE by block | SE by document | 95% interval by document |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Held out | Decode | +0.001635 | 0.000729 | 0.000724 | 0.000413 | +0.000320 to +0.002950 |
| Held out | Prefill | +0.001700 | 0.000812 | 0.000674 | 0.000571 | −0.000116 to +0.003517 |
| Follow-up | Decode | +0.000054 | 0.000422 | 0.000523 | 0.000494 | −0.001034 to +0.001142 |
| Follow-up | Prefill | +0.000195 | 0.000414 | 0.000385 | 0.000353 | −0.000581 to +0.000971 |

A second implementation of the log normalizer independently recomputed all 12,288 paired loss differences on these 16 texts. Each engine's loss difference from FP64 agreed to within 1.1e-14 nats per token.

The loss increase did not reach the warning threshold in the follow-up. Both document intervals have upper endpoints below the increases measured on the four held-out texts. The four-text decode finding failed the original rule against any statistically supported increase. The follow-up cannot establish equal loss or better answers in general.

**Retrospective check.** The practical margin was set after these builds had been measured. All twelve set and mode means fit +0.002. Using the four held-out texts alone, the document mean plus two SEs was +0.002461 in decode and +0.002842 in prefill, too uncertain to clear the validation check. On the separately frozen 12-text follow-up, the corresponding values were +0.001043 and +0.000900. Both fit the margin. These checks use the unrounded measurements. The table above retains the original 95% intervals.

<a id="what-changed-in-the-standard-build"></a>

### How the serving profiles differ

Small errors can enter the recurrent state or change which ten experts a later layer selects. The first two changes below describe `--prefill accurate`. Both serving profiles use the attention and index changes.

- The [large Q8_0 projections](../crates/moeon-hip/kernels/panels.h) in blocks 0 to 19 keep the rounding residuals of the weights and inputs when using packed panels. Panels require at least 320 input rows, 512 output channels and room for the packed operands. The kernel also limits the main matrix accumulator to 256 products before adding the partial sum in FP32.
- [Grouped MXFP4 experts](../crates/moeon-hip/kernels/expert_tiles.h) in those blocks preserve the residuals of the inputs and the intermediate activations. Two FP16 fragments per element fit in the existing FP32 workspace. The panel stripe holds half as many rows.
- [Tiled attention](../crates/moeon-hip/kernels/mqa_tiles.h) in all MQA layers retains the residuals of queries, probabilities and newly projected keys and values. The scaled probabilities keep small terms representable. Residuals for the current inputs occupy temporary space at the end of the score buffer. Earlier positions still use the stored 16-bit KV cache.
- The [attention index](../crates/moeon-hip/kernels/index.h) ranks the current batch using freshly normalized FP32 keys during tiled attention. It reads older keys from the cache. This matters when scores near the 2,048-position cutoff are very close.

For the compensated products, an operand splits into a leading FP16 value and its residual scaled by 2,048 and rounded to FP16. For two split operands, the GPU accumulates the main product and the two first-order corrections in FP32. It omits the product of the residuals. This leaves a small rounding error compared with a full FP32 matrix product. The permanent KV cache and checkpoint weights are unchanged. A one-token decode can change because its starting state came from the prompt.

The standard build also uses the verification build's corrected soft clamp and recurrent softplus. The soft clamp avoids subtracting two nearly equal values near zero. The softplus retains small positive decay terms when adding them to one would erase them.

### Batch size and expert placement

In [the placement check](results/am4-77b46d1-accuracy.json), changing `--hot` from 166 to 174 moved two of 3,092 decode choices. One moved to the FP64 winner and one moved away. Reducing the batch limit from 16,384 to 4,096 preserved every top choice on the four original texts, but some logits changed. The available workspace and the split of CPU and GPU work both affect the result. Match both settings in [exact comparisons](#comparing-captures).

## Accuracy with the FP32 profile

The optional `fp32` feature is a separate verification build. The [seven-text evaluation](results/am4-fp32.json) compared it to an earlier build at `dcca809`. Its lower KL in that study describes that pair of builds. Use the [current engine comparison](#engine-comparison-on-am4) to choose between the two serving profiles.

## Using the FP32 profile

Both builds read the same quantized weights. Both serving profiles use a 16-bit KV cache and FP16 operands for large matrix tiles. [Compensated projections](#how-the-serving-profiles-differ) use a second FP16 value per operand. The `fp32` verification build keeps attention keys, values and sparse index keys in FP32. It uses FP32 vector operations in place of FP16 matrix tiles for prefill. Both profiles now reduce rounding error in the soft clamp near zero and preserve small positive outputs of the recurrent softplus for negative inputs.

Reserve this build for development and verification. Production uses the standard build. FP32 can change scores and generated text. Processing a long prompt takes considerably longer. KV storage doubles from 10 to 20 KiB per token for the target, or from 11.25 to 22.5 KiB with the draft. The FP32 build also omits temporary storage for FP16 panels. These changes can affect placement even with the same `--hot` setting.

Build the verification tool in a separate directory to keep the production binary unchanged. Set the [model paths](setup.md#get-the-model) first. Unset `MOEON_PREFILL` and omit `--prefill` when running the FP32 build.

```sh
cargo build --locked --release --features fp32 --target-dir target/fp32 --example precision
```

The engine splits long FP32 projections and attention into groups of up to 512 rows and checks temperature between groups. For long batches it processes up to 1,024 expert jobs at a time.

To [replay a text](#replaying-a-text), use `tool=target/fp32/release/examples/precision` for the FP32 captures. Use separate files for each build. Compare both sets of scores against a single [CPU FP64 reference](#cpu-reference) with [`--baseline`](#checking-disagreements-against-a-third-calculation). For future speed changes, require bitwise agreement within the same profile.

The [activation check](../examples/activations.rs) compares GPU results with CPU FP64 on 524,327 inputs. The [attention check](../examples/attention.rs) tests cache writes across two noncontiguous pages in the ninth layer. It checks both the fused and separate writes and reads back values that fall between adjacent FP16 numbers. Both checks run without a checkpoint.

```sh
cargo run --locked --release --features fp32 --target-dir target/fp32 --example activations
cargo run --locked --release --features fp32 --target-dir target/fp32 --example attention
```

## Quick check for performance changes

Use the [quick replay](../examples/precision/quick.rs) to catch changes to inference while tuning. It compares with a trusted build on the same machine. The [FP64 evaluation](#accuracy-requirements) measures how close that build is to the mathematical reference.

Set `MOEON_MODEL` and the same worker, cache and expert profile settings you use for the optimization. Set `MOEON_MTP` to the matching draft head to include proposal checks. A run without the head explicitly reports that it skipped proposals. Stop any other inference workload before loading the model.

On the trusted revision, create a local reference once per profile. The command refuses to overwrite an existing file. From v0.1.0, `--prefill fast` records the fixture ID `fast-scaled-q8`. Older `fast` fixtures belong to the initial arithmetic and will fail the profile check. Keep those files for historical comparisons. The fixture IDs for Moeon (increased precision) and FP32 are unchanged.

```sh
mkdir -p results
cargo run --locked --release --example precision -- quick --prefill fast --save results/quick-fast.bin
cargo run --locked --release --example precision -- quick --prefill accurate --save results/quick-accurate.bin
```

After each performance change, rebuild and compare. For a production fixture saved before profiles were introduced, use `--prefill accurate` with its original path.

```sh
cargo run --locked --release --example precision -- quick --prefill fast --check results/quick-fast.bin
cargo run --locked --release --example precision -- quick --prefill accurate --check results/quick-accurate.bin
```

The default settings are `--hot 166 --batch 16384`. Keep both settings, the checkpoint, draft head, GPU and starting placement fixed. To test a different configuration, create a separate baseline with the trusted revision. If a comparison fails, investigate the first reported difference before measuring speed. Keep the original file.

The replay uses synthetic code and fixed token histories. It processes prompts of 47, 321 and 4,097 tokens, verifies groups of one to four inputs, rolls back uncommitted inputs and exercises the compact greedy head. A batch limit of 4,096 shortens the last prompt by one token. A final eight-lane pass checks packed prefill and single-token decode. Draft outputs never determine which tokens the target sees.

The 49 MiB file records the input IDs, key settings, 49 full vocabulary rows, three compact greedy choices and their score tables, and 30 proposals when the draft is enabled. The check fails on any changed bit, including the sign of zero, or on missing or trailing data. The timed replay checked the original `77b46d1` fixture in 2.77 seconds after model load on the AM4 host, 39.17 seconds including load and cleanup. Building a new binary takes additional time.

The same command now reports phase totals after the complete replay succeeds. Timings stay out of the fixture. The three prefill rows correspond to the three prompt lengths. Verification groups together calls of the same width, including committing the first input and rolling back the rest. The table also covers draft proposals when enabled, compact greedy decode and eight-lane prefill and decode.

Read `wall_ms` as elapsed time in the engine calls. Subtracting `pause_ms` gives `active_ms`. The counters show CPU expert jobs and expert pairs copied to the GPU. Rows include work later rolled back. These short intervals help locate changes. Use [paired measurements](optimizations.md#between-optimizations) to confirm throughput gains.

Before merging a speed change, repeat [exact comparisons](#comparing-captures) on the affected workloads, including longer contexts, other placements and live requests where relevant. A numerical correction needs fresh [independent evidence](#cpu-reference) before it can become the trusted baseline.

## What to compare

Give each engine the same sequence of token IDs, including the same special tokens. After a prediction, feed the next ID from the sequence even if the engine predicted something else. This keeps later inputs identical. Turn off sampling and speculative proposals. Compare these paths separately.

- **Prefill** processes the entire text together. The engine saves the selected hidden rows from that pass and projects them to the vocabulary in groups of at most 16.
- **Decode** processes the initial context together and then consumes one recorded token at a time.

For each position, let `p` be the reference distribution and `q` the candidate distribution. Both use a softmax over all 262,144 logits, including control tokens.

| Metric | Interpretation |
| --- | --- |
| KL divergence | `sum(p * (ln p - ln q))` in nats. Lower means closer to the reference. |
| Total variation | `sum(abs(p - q)) / 2`. A value of 0.01 means one percent of probability mass moved. |
| Top-1 agreement | Fraction with the same highest-scoring token. Exact ties favor the lowest token ID. |
| Change in next-token loss | `ln p(y) - ln q(y)` for the actual following ID `y`. A positive value means the candidate assigned less probability to that ID. |

For nearly identical distributions the positive and negative terms of KL can cancel in floating-point arithmetic. The comparison tool sums the softmax weights with compensation and adds `q - p` to each KL term. This leaves the exact sum unchanged and lets the tool accumulate nonnegative contributions. For small differences it evaluates each term as `p * (expm1(d) - d)`, with `d = ln q - ln p`. A small nonzero result prints in scientific notation. Use `--exact` to test whether every score has the same bits.

Pool individual positions across cases, respecting the boundary between texts. Each mean comes with its sample standard deviation divided by the square root of the number of observations. Positions in a document share context, so these standard errors describe variation within the sample. Repeat a run and inspect how much the result changes with execution settings or batch size. Test task quality separately with known answers, tool calls and file rewrites.

## Replaying a text

Build the example and select the checkpoint and expert placement settings used for the test. The example needs a Git checkout containing [the frozen version of `gguf.rs`](https://github.com/tuukka-miettinen/moeon/blob/6909c4afba26ee153cf5ecdcdc13a49da5e4d6f5/crates/moeon-core/src/gguf.rs). With a source archive, save that file as `$work/text` in place of the `git show` step. For another UTF-8 document, allow at least 3,073 token IDs after adding BOS and record the new input hash. The tokenizer adds no chat template. Keep inputs and score files outside the repository. Each output row takes 1 MiB.

```sh
cargo build --release --locked --example precision
tool=target/release/examples/precision
work=$(mktemp -d)
git show 6909c4a:crates/moeon-core/src/gguf.rs > "$work/text"
"$tool" tokenize "$work/text" > "$work/all.ids"
head -n 3073 "$work/all.ids" | paste -sd ' ' > "$work/test.ids"
sha256sum "$work/test.ids"
for mode in prefill decode
do
    "$tool" capture --ids "$work/test.ids" --mode "$mode" \
        --from 2688 --end 3072 --hot 166 --batch 16384 --out "$work/$mode.bin"
done
```

The SHA-256 digest should match the `rust` entry in the [input manifest](results/am4-precision.json). The capture saves 384 rows. The first is the prediction after consuming 2,689 tokens. The last predicts the token in position 3,073 using the preceding 3,072 tokens. Positions here are one-based. The extra ID supplies the final label and never enters the engine. Without that ID the comparator omits only the last loss term.

### CPU reference

The `reference` command implements a separate forward pass for the 40-block NemoChonk MXFP4 checkpoint. It shares the GGUF reader and the input IDs with the engine. It decodes the weight blocks directly to FP64, keeps the full history in FP64 and evaluates every selected expert in FP64. For an exact tie at the sparse attention cutoff, the lower position wins. The final vocabulary scores are rounded to FP32 for the file.

After 2,048 inputs, the attention index chooses 2,048 positions for each query. Several keys can score exactly zero when all four rectified dot products vanish. If that tie spans the cutoff, more than one selection satisfies the ranking. The reference reports how often this happens in each layer. To isolate the effect of this choice, repeat the reference run with `--index-ties lane` and a different output file. This breaks ties in the GPU selector's order, first by the zero-based position modulo 256 and then by position. All calculations stay in FP64. The main tables use the default `--index-ties position`.

A cross-check compared this command with the standalone FP64 evaluator used for the original comparison. On the Python and Rust texts they agreed on all 768 first choices. Across 201,326,592 saved FP32 scores, 73 differed, by at most 4.77 × 10⁻⁷. The longer text exercises sparse attention beyond 2,048 tokens.

On Linux this command needs the LP64 version of OpenBLAS (`libopenblas.so.0`). It uses eight Rust workers and one BLAS thread per worker. The server and other precision commands do not load OpenBLAS. For a CPU-only build, set `MOEON_CPU_ONLY=1` when building the example and skip the GPU capture step. Use an idle machine with enough memory for the model and intermediate rows. Monitor CPU temperature and available memory. A long reference run can take several minutes.

```sh
OPENBLAS_NUM_THREADS=1 "$tool" reference --ids "$work/test.ids" \
    --from 2688 --end 3072 --out "$work/reference.bin"
"$tool" compare --ids "$work/test.ids" --from 2688 \
    --reference "$work/reference.bin" --candidate "$work/decode.bin"
```

### Comparing with llama.cpp on the CPU

The optional [llama.cpp capture program](../examples/precision/llama-capture.c) uses the C API from build `b13762`. Compile it separately with matching headers and shared libraries. The test machine used the dynamically loaded Haswell CPU backend and eight threads. Use an idle host with enough RAM to read both shards. Each run loads the model once and uses only the supplied IDs. The two cache settings change K and V together.

Set `LLAMA_SRC` to the matching llama.cpp source checkout and `LLAMA_LIB` to the directory containing the shared libraries and CPU backend. Continue from the Rust text example above.

```sh
cc -std=c17 -O2 -Wall -Wextra -fno-fast-math \
    -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
    -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" \
    examples/precision/llama-capture.c -lllama -lggml -lggml-base -lm \
    -o "$work/llama-capture"

set -- "$MOEON_MODEL"/*-00001-of-00002.gguf
for mode in decode prefill
do
    for cache in f16 f32
    do
        file="$work/llama-$mode-$cache.bin"
        OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE "$work/llama-capture" \
            "$LLAMA_LIB/libggml-cpu-haswell.so" "$1" "$work/test.ids" \
            2688 3072 "$mode" "$cache" "$file"
        "$tool" compare --ids "$work/test.ids" --from 2688 \
            --reference "$file" --candidate "$work/$mode.bin"
    done
done
```

Check the log for the cache type, backend and Flash Attention setting. The optional last argument sets the microbatch size, which defaults to 512. Prefill takes up to 8,192 inputs in one submission. For a prefill longer than 4,096 inputs, the program increases the batch size to the input length and keeps the selected microbatch size. Decode feeds the unscored prefix in chunks of up to 4,096, followed by one input at a time. Use fresh output filenames when repeating a measurement.

The program ran on the Python input in both modes with both cache types. All four runs matched their original captures bit for bit, with 100,663,296 FP32 scores per run.

### Comparing with llama.cpp on Vulkan

To repeat the Vulkan row above, work from a **separate copy** of [the CPU capture program](../examples/precision/llama-capture.c), the b13762 headers and the shared libraries from that build. The host stores expert weights for layers below 36, as in the [server run](performance.md#llamacpp-on-vulkan). A single sequence occupies one of eight slots. The 4,096-token logical batch from the CPU comparison lets every prefill fit in a single submission. The 2,048-token microbatch, expert cache, context and KV format match the Vulkan server. The captures omit the draft head and request the full vocabulary at every scored position.

<details>
<summary>Vulkan capture settings and invocation</summary>

Update the first comment and the context error message from CPU to Vulkan. After the CPU device check, replace the block from `llama_backend_init();` through `model_params.load_mtp = false;` with this setup.

```c
    const char *backend = getenv("LLAMA_VULKAN");
    require(backend && ggml_backend_load(backend), "Cannot load Vulkan backend");
    ggml_backend_dev_t gpu = ggml_backend_dev_by_name("Vulkan0");
    require(gpu && ggml_backend_dev_type(gpu) == GGML_BACKEND_DEVICE_TYPE_GPU,
            "Expected Vulkan0 GPU");
    ggml_backend_dev_t devices[] = {gpu, NULL};
    const struct llama_model_tensor_buft_override overrides[] = {
        {"^blk\\.([0-9]|[12][0-9]|3[0-5])\\.ffn_(up|down)_exps\\.weight$",
         ggml_backend_cpu_buffer_type()},
        {NULL, NULL},
    };
    llama_backend_init();
    struct llama_model_params model_params = llama_model_default_params();
    model_params.devices = devices;
    model_params.tensor_buft_overrides = overrides;
    model_params.n_gpu_layers = -1;
    model_params.load_mode = LLAMA_LOAD_MODE_NONE;
    model_params.load_mtp = false;
```

Replace the single assignment starting with `p.offload_kqv =` with these settings. Each text in this test scores 384 positions. With eight slots, the context must reserve at least eight output rows even when decoding one token.

```c
    p.n_ctx = LIMIT;
    p.n_seq_max = 8;
    // Reserve room for all eight slots even when scoring one token.
    p.n_outputs_max = p.n_outputs_max_per_seq = end - from;
    p.kv_unified = true;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.moe_cache_size = (size_t)8064 << 20;
    p.moe_cache_cpu_share = 0;
    p.offload_kqv = p.op_offload = true;
    p.embeddings = false;
```

Compile this copy with the same compiler options as the CPU program and use a distinct output name. Place the resulting executable at `$work/vkcapture`. Keep Vulkan0 idle and use independent hardware monitoring. Set the input file and interval from the [table of inputs](#inputs-and-execution). For example, the Rust text starts scoring after 2,688 inputs.

```sh
export LLAMA_VULKAN="$LLAMA_LIB/libggml-vulkan.so"
set -- "$MOEON_MODEL"/*-00001-of-00002.gguf
for mode in decode prefill
do
    OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE "$work/vkcapture" \
        "$LLAMA_LIB/libggml-cpu-haswell.so" "$1" "$work/test.ids" \
        2688 3072 "$mode" f16 "$work/vulkan-$mode.bin" 2048
done
```

Check the device and cache sizes in the log. On this host the 8,064 MiB request allocated 8,061.19 MiB for 2,528 cache slots with 42,432 MiB of host experts. Use FP64 as the reference when [comparing the outputs](#comparing-captures).

</details>

### Comparing captures

For an external reference, save the same positions in the same vocabulary order as little-endian FP32 scores before applying softmax. The binary format has no header. Confirm the model, token sequence, start position and row count independently. The following example measures the effect of batching with the two files just generated.

```sh
"$tool" compare --ids "$work/test.ids" --from 2688 \
    --reference "$work/decode.bin" --candidate "$work/prefill.bin" \
    --rows "$work/positions.csv"
```

For the [numerical checks](#accuracy-requirements), supply the CPU FP64 output as `--reference`. The example below checks one text. To evaluate a complete set, repeat the four input options together for every document in that set, in one command per mode. The tool pools all positions in a command. It cannot infer the reference engine, input set or mode from raw files.

```sh
"$tool" compare --check-accuracy --ids "$work/test.ids" --from 2688 \
    --reference "$work/reference.bin" --candidate "$work/decode.bin"
```

Without a baseline, `--check-accuracy` checks only the top-1 count and mean KL. For a numerical correction, add `--baseline` for each case to enforce the [paired loss limit](#loss-limit-for-numerical-corrections). Each text must have at least one known next-token label. The optional final ID counts as a label. Report development and independent validation separately.

For example, after saving matching captures of each validation text as `*.fp64`, `*.before` and `*.after`, run the following for one mode. Repeat all five input options for every additional document. Substitute the corresponding start indices.

```sh
"$tool" compare --check-accuracy --independent \
    --ids "$work/a.ids" --from 640  --reference "$work/a.fp64" \
    --baseline "$work/a.before" --candidate "$work/a.after" \
    --ids "$work/b.ids" --from 1408 --reference "$work/b.fp64" \
    --baseline "$work/b.before" --candidate "$work/b.after"
```

`--independent` also checks the document mean plus two standard errors and rejects repeated input histories. Omit it on development sets. A validation set cannot override a failed set mean, top-1 or KL check.

`--check-agreement` checks only the 99% top-1 threshold and can reproduce the historical llama.cpp comparison. For a speed change, replay identical settings against the unchanged Moeon build as `--reference` and use `--exact` to require identical bits for every score. Also check the draft and live behavior under the [accuracy rule](../README.md#accuracy-first).

### Checking disagreements against a third calculation

Supply an optional `--baseline` per document to compare two engines with the same reference. For example, after the CPU runs above, this measures the distance of each engine from FP64 and shows which token FP64 picked where the engines disagreed.

```sh
"$tool" compare --ids "$work/test.ids" --from 2688 \
    --reference "$work/reference.bin" --candidate "$work/decode.bin" \
    --baseline "$work/llama-decode-f32.bin" --rows "$work/paired.csv"
```

The paired changes subtract the baseline's error from the candidate's error at each position before computing the mean and standard error. A negative change in KL or total variation means the candidate was closer to the reference on average. A negative change in loss means it assigned more probability to the observed next tokens on a log scale. The CSV includes each engine’s metrics against the reference.

Top-1, KL and bitwise comparisons always use `--reference`. Supplying `--baseline` alone reports paired measurements. Combining it with `--check-accuracy` applies the loss limit against that baseline, so use the unchanged Moeon build for that check.
