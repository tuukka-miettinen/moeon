# Checking inference accuracy

We measure two different things. **Numerical accuracy** asks how closely the engine evaluates the weights stored in the model. **Compatibility** asks whether two implementations pick the same token. A close race between two tokens can change the winner even when the distributions are almost identical.

The [AM4 results](performance.md#precision-checks-on-am4) use the same two NemoChonk MXFP4_MOE GGUF shards for every engine. The independent CPU calculation expands the stored weights to FP64 in blocks and keeps the recurrent state, attention and expert routing in FP64. Increasing arithmetic precision cannot recover information lost when the checkpoint was quantized. For compatibility, the two llama.cpp runs use FP16 or FP32 for the key and value cache. Those settings describe the cache alone.

## Accuracy requirements

The [accuracy rule](../README.md#accuracy-first) requires at least 99% top-1 agreement with FP64 and mean KL(FP64 ‖ moeon) at most 0.0005 nats. Apply both limits before rounding. Pool the positions within each fixed set of texts and check prefill and decode separately. Combining all seven texts would hide the decode miss on the additional set.

| Standard build | FP64 matches | Minimum matches | Mean KL in nats | Numerical checks |
| --- | ---: | ---: | ---: | --- |
| Original four, decode | 1,523 / 1,536 | 1,521 | 0.0003751 | Pass |
| Original four, prefill | 1,528 / 1,536 | 1,521 | 0.0004282 | Pass |
| Additional three, decode | 1,140 / 1,152 | 1,141 | 0.0003914 | **Miss by one choice** |
| Additional three, prefill | 1,143 / 1,152 | 1,141 | 0.0004264 | Pass |

The [additional inputs](#additional-inputs-and-checks) had 12 decode disagreements against a limit of 11. Two occurred in the narrative, six in the README and four in the Rust source. The [full measurements](#accuracy-with-the-fp32-profile) include uncertainty and loss on the observed next tokens.

The separate [404-position diagnostic](performance.md#precision-checks-on-am4) illustrates why we check both metrics. Standard decode matched 401 choices (99.26%) but exceeded the KL limit at 0.000825 nats.

Use [`compare --check-accuracy`](#comparing-captures) for the two numerical checks. Review next-token loss separately. For a numerical correction, use [paired differences](#checking-disagreements-against-a-third-calculation) against the unchanged build on the same labels. Investigate any increase and reject a statistically supported regression. Account for shared context when interpreting uncertainty. For a speed change, require [bit-for-bit agreement](../README.md#accuracy-first) even when both builds meet the numerical limits.

## Four fixed texts on AM4

We recorded 384 predictions per document, each with a known next token. Every engine received exactly the same history at each position. The [per-document results](results/am4-precision.json) include the token sequence digests, test settings, and counts for each comparison. The earlier [404-position decode replay](performance.md#precision-checks-on-am4) is a separate test.

### Compatibility with llama.cpp

These counts measure compatibility with llama.cpp. The earlier 99% compatibility target allowed **15 differences per column** on 1,536 positions. The archived reports retain those comparisons for diagnosis. The current accuracy rule uses FP64 as the reference.

| Output | FP16 KV, decode | FP32 KV, decode | FP16 KV, prefill | FP32 KV, prefill |
| --- | ---: | ---: | ---: | ---: |
| moeon | 1,515 (98.63%) | 1,512 (98.44%) | 1,521 (99.02%) | 1,520 (98.96%) |
| Pyroclast | 1,517 (98.76%) | 1,515 (98.63%) | 1,524 (99.22%) | 1,525 (99.28%) |
| Independent FP64 | 1,511 (98.37%) | 1,508 (98.18%) | 1,519 (98.89%) | 1,518 (98.83%) |

Only the FP16 prefill comparison met the earlier target. The FP32 prefill comparison missed by one choice. The two decode comparisons missed by six and nine choices. The two llama.cpp runs agreed with each other at 1,530 positions in each mode.

For **16 of 21** decode differences with the FP16 cache and **19 of 24** with the FP32 cache, FP64 chose moeon's token. In each comparison FP64 chose llama.cpp's token four times and a third token once. Even fixing every disagreement where moeon missed the FP64 winner would leave too many differences to pass. In prefill, FP64 chose moeon's token on 12 of 15 and 13 of 16 disagreements respectively.

There is a limit to how closely any engine can match both calculations on these decode inputs. The FP32 cache run and FP64 disagree at 28 positions. An engine that differs from that llama.cpp run at most 15 times must differ from FP64 at least 13 times. That leaves **at most 1,523 FP64 matches**. moeon already has 1,523. One more FP64 match would put 99% llama.cpp agreement out of reach on this sample.

### Closeness to the FP64 calculation

| Engine and mode | Same top choice | Mean KL in nats | Mean total variation | Change in loss, nats/token |
| --- | ---: | ---: | ---: | ---: |
| moeon decode | 1,523 | 0.000375 ± 0.000035 | 0.487% | −0.00008 ± 0.00088 |
| Pyroclast decode | 1,524 | 0.000448 ± 0.000055 | 0.510% | −0.00017 ± 0.00095 |
| llama.cpp FP16 KV decode | 1,511 | 0.001249 ± 0.000090 | 0.958% | +0.00120 ± 0.00154 |
| llama.cpp FP32 KV decode | 1,508 | 0.001292 ± 0.000099 | 0.966% | +0.00123 ± 0.00155 |
| moeon prefill | 1,528 | 0.000428 ± 0.000046 | 0.523% | −0.00137 ± 0.00103 |
| Pyroclast prefill | 1,527 | 0.000524 ± 0.000119 | 0.515% | −0.00067 ± 0.00103 |
| llama.cpp FP16 KV prefill | 1,519 | 0.001249 ± 0.000083 | 0.977% | −0.00086 ± 0.00178 |
| llama.cpp FP32 KV prefill | 1,518 | 0.001513 ± 0.000198 | 1.025% | −0.00077 ± 0.00189 |

moeon had the lowest mean KL in each mode on this sample. Its paired difference from Pyroclast was −0.000073 ± 0.000051 nats in decode and −0.000095 ± 0.000109 in prefill. The ranking varied by document. One first choice separates the two engines in each mode, in opposite directions. The loss estimates give little evidence that one engine predicts the observed text better. The ± values are descriptive standard errors over positions.

### Inputs and execution

Use the beginning of each file at commit `6909c4a` with a single BOS token. Both tokenizers agreed on every text token in the files. Each row of the table starts a new conversation. The final ID supplies a label only.

| Source | Unscored inputs | Inputs consumed | IDs including final label |
| --- | ---: | ---: | ---: |
| `tools/workflow.py` | 640 | 1,024 | 1,025 |
| `docs/agents.md` | 1,408 | 1,792 | 1,793 |
| `crates/moeon-core/src/gguf.rs` | 2,688 | 3,072 | 3,073 |
| `docs/results/am4-pyroclast-063.json` | 3,712 | 4,096 | 4,097 |

We used one Ryzen 7 5700X, 96 GiB DDR4-3200 and an RX 7900 XTX. We disabled speculation for all score comparisons.

- **moeon** used the code in `aec25bf` with a fan warmup, AM4 CPU workers, 4,648 permanent expert slots (`--hot 166`), a 16,384-token batch limit and a local expert profile. The [HTTP throughput run](performance.md#live-output-comparison) used `--hot 174` and speculative generation.
- **Pyroclast 0.6.3** used its `logits` command with eight slots, eight threads, 4,891 permanent experts, a 65,536-token context, a 16,384-token chunk and ordinary host pages. It issued a SharedSignalPool warning during shutdown. All eight captures had the expected length and finite scores.
- **llama.cpp b13762** ran on the Haswell CPU backend with eight threads, Flash Attention, weight repacking disabled, context 8,192, batch 4,096 and microbatch 512. The logs confirmed the requested cache types. Prefill used a single submission, split internally into microbatches.
- **FP64** used a separate GGUF reader and double-precision CPU math, with one OpenBLAS thread per worker. Only the saved vocabulary scores were rounded to FP32.

On `docs/agents.md`, we repeated both moeon runs and also captured both modes with the public example, which omits the warmup. Each capture reproduced all 100,663,296 FP32 scores of its original mode bit for bit. Reducing the llama.cpp FP16 decode microbatch from 512 to 256 on this text also left every saved score unchanged.

We also repeated the [FP64 reference](#cpu-reference) with a different rule for ties in the attention index. Only block 22 had ties at the cutoff. It tied on 637 of 1,024 eligible queries in the Rust input and 324 of 2,048 in the JSON input. Changing the tie rule left every FP64 first choice unchanged. The mean KL against FP64 for standard moeon moved from 0.000375138 to 0.000375258 in decode and from 0.000428183 to 0.000428041 in prefill.

## Accuracy with the FP32 profile

The [FP32 verification build](#using-the-fp32-profile) came closer to the independent FP64 calculation on all seven texts, measured by mean KL in each mode. We kept the four original texts separate from the three additional ones. The [full results](results/am4-fp32.json) include each document, the alternative attention tie rule and the paired measurements. See the [timing comparison](performance.md#fp32-timing-on-am4) for the cost of processing prompts and generating replies.

| Texts | Mode | Profile | Same first choice as FP64 | Mean KL in nats | Total variation | Loss change in nats/token |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Original four | Decode | Standard | 1,523 / 1,536 | 0.0003751 ± 0.0000347 | 0.4869% | −0.000085 ± 0.000882 |
| Original four | Decode | FP32 | 1,534 / 1,536 | 0.0000222 ± 0.0000114 | 0.0431% | −0.000265 ± 0.000158 |
| Original four | Prefill | Standard | 1,528 / 1,536 | 0.0004282 ± 0.0000455 | 0.5229% | −0.001369 ± 0.001026 |
| Original four | Prefill | FP32 | 1,535 / 1,536 | 0.0000156 ± 0.0000111 | 0.0264% | −0.000118 ± 0.000123 |
| Additional three | Decode | Standard | 1,140 / 1,152 | 0.0003914 ± 0.0000397 | 0.5633% | +0.000236 ± 0.001146 |
| Additional three | Decode | FP32 | 1,152 / 1,152 | 0.0000089 ± 0.0000031 | 0.0307% | −0.000113 ± 0.000105 |
| Additional three | Prefill | Standard | 1,143 / 1,152 | 0.0004264 ± 0.0000367 | 0.6225% | +0.000182 ± 0.001119 |
| Additional three | Prefill | FP32 | 1,151 / 1,152 | 0.0000319 ± 0.0000046 | 0.0945% | −0.000432 ± 0.000240 |

On the four original texts, mean KL fell by 94.1% in decode and 96.4% in prefill. The improvement varied across positions. Of 14 changed decode choices, 12 moved to the FP64 winner, one moved away and one switched from one incorrect choice to another. All seven changed prefill choices moved to the FP64 winner. On the additional texts, mean KL fell by 97.7% and 92.5%. Twelve decode choices and eight prefill choices moved to the FP64 winner. None moved away. Changing the reference tie rule left all first choices unchanged.

One position in the JSON file, at context length 3,984, accounted for 49.7% of the FP32 build's total KL in decode and 70.9% in prefill on the original texts. Both modes chose the FP64 winner there. Across positions, the largest score gap between the FP64 winner and the token selected in decode grew from 0.149 to 0.156 despite fewer misses.

We dropped each document in turn and recomputed the reduction in mean KL on the remaining documents. The reduction ranged from 90.0% to 97.4% in decode and 93.7% to 99.4% in prefill on the original set. On the additional set it ranged from 95.9% to 99.3% in decode and 87.0% to 97.5% in prefill.

These measurements show closer arithmetic on this checkpoint. The paired changes in loss on the observed text were within two standard errors of zero in all four comparisons. Generated answers can still diverge after a single different choice.

### Compatibility on the same histories

These counts compare the most likely token with llama.cpp using each KV cache setting. The earlier compatibility test allowed 15 differences on the original set and 11 on the additional set. The FP32 profile exceeded those counts in every column, even though it passed both FP64 numerical checks on each set and in each mode.

| Texts | Profile | FP16 KV, decode | FP32 KV, decode | FP16 KV, prefill | FP32 KV, prefill |
| --- | --- | ---: | ---: | ---: | ---: |
| Original four, 1,536 positions | Standard | 1,515 | 1,512 | 1,521 | 1,520 |
| Original four, 1,536 positions | FP32 | 1,511 | 1,508 | 1,520 | 1,519 |
| Additional three, 1,152 positions | Standard | 1,121 | 1,122 | 1,126 | 1,134 |
| Additional three, 1,152 positions | FP32 | 1,125 | 1,124 | 1,128 | 1,132 |

On the original four texts, when the FP32 build and llama.cpp disagreed in decode, FP64 chose moeon's token in 24 of 25 cases with the FP16 cache and 27 of 28 with the FP32 cache. It chose llama.cpp's token once in each comparison. In prefill it chose moeon's token at all 16 disagreements with the FP16 cache and all 17 with the FP32 cache. On the additional three texts, FP64 chose moeon's token on every disagreement in all four comparisons.

The [same limit on agreement](#compatibility-with-llamacpp) applies to the additional texts. The llama.cpp FP32 cache decode run differed from FP64 at 28 positions. Passing the 11-difference limit would require missing at least 17 FP64 choices. Even the standard build missed only 12.

### Additional inputs and checks

We used the [same scoring protocol](#inputs-and-execution) on a synthetic English narrative (960 inputs), `README.md` (2,304) and `crates/moeon-core/src/engine.rs` (8,192). The repository files came from `6909c4a`. The English text is unpublished. We scored the final 384 inputs per text and kept one extra label. The llama.cpp batch limit for the 8,192-input prefill was 8,192. Its microbatch stayed at 512. The 8K decode prefix used two chunks.

Both moeon builds started with 4,648 permanent expert slots. The FP32 build changes the space available for temporary experts. Its changes in precision and placement are measured together. We also compared its smaller GPU launches with the original FP32 prototype. All 805,306,368 scores on the four original texts and all 105,906,176 on the separate 404-position decode replay were bit-identical. On that replay the FP32 build matched all 404 FP64 winners. Its mean KL was 0.0000373 ± 0.0000077 nats, down from 0.0008255 ± 0.0000968 for standard. It matched 400 choices from llama.cpp with FP16 KV and 399 with FP32 KV.

Running the public scoring tool again on `gguf.rs` decode and `docs/agents.md` prefill reproduced all 201,326,592 FP32 scores from the measurement build bit for bit. The release builds also passed exact workspace checks at both 4K and 16K. Each profile reproduced 60,030,976 scores and 592 draft proposals when borrowing temporary expert storage.

The [activation check](../examples/activations.rs) found that the largest distance from the FP64 result rounded to FP32 fell from 345 to 4 representable steps for the soft-clamped square. Across the synthetic sweep, the standard softplus rounded 125,866 positive results to zero. The FP32 version preserved all of them. These inputs deliberately include very negative numbers.

### Comparing different batch sizes

The [smoke test](../examples/smoke.rs) isolates checkpoint restoration from changes in batch size. With sparse experts enabled, a 17-token prompt in one pass uses the `column_down` reduction. Splitting it anywhere puts both parts at or below 16 rows, where each output combines eight partial sums. In the standard build the largest score difference between the one-pass and split runs was 0.00009251. In the FP32 build it was 0.00000763. The winning token stayed the same in these tests.

With fixed GPU placement, both releases matched the independent split exactly at all 16 cut positions, including after appending a different continuation to the parent. With the original row layout, the standard build also matched the unsplit prompt bit for bit. Keep batch boundaries and placement identical when [testing a speed change](../README.md#accuracy-first).

## Using the FP32 profile

Both builds read the same quantized weights. The default uses a 16-bit KV cache and FP16 inputs for large matrix tiles. The `fp32` verification build keeps attention keys, values and sparse index keys in FP32. It uses FP32 vector operations in place of FP16 matrix tiles for prefill. Two changes to the GPU activation functions reduce rounding error in the soft clamp near zero and preserve small positive outputs of the recurrent softplus for negative inputs.

Reserve this build for development and verification. Production uses the standard build. FP32 can change scores and generated text. Processing a long prompt takes considerably longer. KV storage doubles from 10 to 20 KiB per token for the target, or from 11.25 to 22.5 KiB with the draft. The FP32 build also omits temporary storage for FP16 panels. These changes can affect placement even with the same `--hot` setting.

Build the verification tool in a separate directory to keep the production binary unchanged. Set the [model paths](../README.md#getting-started-for-ai-agents) first.

```sh
cargo build --locked --release --features fp32 --target-dir target/fp32 --example precision
```

The [FP32 timing runs](performance.md#fp32-timing-on-am4) used `MOEON_JUNCTION_C=72`. The engine splits long FP32 projections and attention into groups of up to 512 rows and checks temperature between groups. For long batches it processes up to 1,024 expert jobs at a time.

To [replay a text](#replaying-a-text), use `tool=target/fp32/release/examples/precision` for the FP32 captures. Use separate files for each build. Compare both sets of scores against a single [CPU FP64 reference](#cpu-reference) with [`--baseline`](#checking-disagreements-against-a-third-calculation). For future speed changes, require bitwise agreement within the same profile.

The [activation check](../examples/activations.rs) compares GPU results with CPU FP64 on 524,327 inputs. The [attention check](../examples/attention.rs) tests cache writes across two noncontiguous pages in the ninth layer. It checks both the fused and separate writes and reads back values that fall between adjacent FP16 numbers. Both checks run without a checkpoint.

```sh
cargo run --locked --release --features fp32 --target-dir target/fp32 --example activations
cargo run --locked --release --features fp32 --target-dir target/fp32 --example attention
```

## Quick check for performance changes

Use the [quick replay](../examples/precision/quick.rs) to catch changes to inference while tuning. It compares with a trusted build on the same machine. The [FP64 evaluation](#accuracy-requirements) measures how close that build is to the mathematical reference.

Set `MOEON_MODEL` and the same worker, cache and expert profile settings you use for the optimization. Set `MOEON_MTP` to the matching draft head to include proposal checks. A run without the head explicitly reports that it skipped proposals. Stop any other inference workload before loading the model.

On the trusted revision, create a local reference once. The command refuses to overwrite an existing file.

```sh
mkdir -p results
cargo run --locked --release --example precision -- quick --save results/quick.bin
```

After each performance change, rebuild and compare in one command.

```sh
cargo run --locked --release --example precision -- quick --check results/quick.bin
```

The default settings are `--hot 166 --batch 16384`. Keep both settings, the checkpoint, draft head, GPU and starting placement fixed. To test a different configuration, create a separate baseline with the trusted revision. If a comparison fails, investigate the first reported difference before measuring speed. Keep the original file.

The replay uses synthetic code and fixed token histories. It processes prompts of 47, 321 and 4,097 tokens, verifies groups of one to four inputs, rolls back uncommitted inputs and exercises the compact greedy head. A batch limit of 4,096 shortens the last prompt by one token. A final eight-lane pass checks packed prefill and single-token decode. Draft outputs never determine which tokens the target sees.

The 49 MiB file records the input IDs, key settings, 49 full vocabulary rows, three compact greedy choices and their score tables, and 30 proposals when the draft is enabled. The check fails on any changed bit, including the sign of zero, or on missing or trailing data. On the AM4 host the replay took about three seconds after loading the model. The full command took about 39 seconds with an up-to-date release binary.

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

Build the example and select the checkpoint and expert placement settings used for the test. The following commands use one UTF-8 document with at least 3,073 token IDs after adding BOS. The tokenizer adds no chat template. Keep inputs and score files outside the repository. Each output row takes 1 MiB.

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

We checked this command against the standalone FP64 evaluator used for the tables above. On the Python and Rust texts they agreed on all 768 first choices. Across 201,326,592 saved FP32 scores, 73 differed, by at most 4.77 × 10⁻⁷. The longer text exercises sparse attention beyond 2,048 tokens.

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

We checked this program on the Python input in both modes with both cache types. All four runs matched their original captures bit for bit, with 100,663,296 FP32 scores per run.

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

`--check-accuracy` checks the top-1 count and mean KL. `--check-agreement` checks only the 99% top-1 threshold and can reproduce the historical llama.cpp comparison. Neither checks statistical support for a change in loss. For a speed change, replay identical settings against the unchanged moeon build and use `--exact` to require identical bits for every score. Also check the draft and live behavior under the [accuracy rule](../README.md#accuracy-first).

### Checking disagreements against a third calculation

Supply an optional `--baseline` per document to compare two engines with the same reference. For example, after the CPU runs above, this measures the distance of each engine from FP64 and shows which token FP64 picked where the engines disagreed.

```sh
"$tool" compare --ids "$work/test.ids" --from 2688 \
    --reference "$work/reference.bin" --candidate "$work/decode.bin" \
    --baseline "$work/llama-decode-f32.bin" --rows "$work/paired.csv"
```

The paired changes subtract the baseline's error from the candidate's error at each position before computing the mean and standard error. A negative change in KL or total variation means the candidate was closer to the reference on average. A negative change in loss means it assigned more probability to the observed next tokens on a log scale. The CSV includes each engine’s metrics against the reference.

All three checks compare `--candidate` with `--reference`. Supplying `--baseline` adds paired measurements without changing the checks.
