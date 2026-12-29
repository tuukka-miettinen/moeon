# Checking inference accuracy

We measure two different things. **Numerical accuracy** asks how closely the engine evaluates the weights stored in the model. **Compatibility** asks whether two implementations pick the same token. A close race between two tokens can change the winner even when the distributions are almost identical.

The [AM4 results](performance.md#precision-checks-on-am4) use the same two NemoChonk MXFP4_MOE GGUF shards for every engine. The independent CPU calculation expands the stored weights to FP64 in blocks and keeps the recurrent state, attention and expert routing in FP64. Increasing arithmetic precision cannot recover information lost when the checkpoint was quantized. For compatibility, the two llama.cpp runs use FP16 or FP32 for the key and value cache. Those settings describe the cache alone.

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

Pool individual positions across cases, respecting the boundary between texts. Each mean comes with its sample standard deviation divided by the square root of the number of observations. Positions in a document share context, so these standard errors describe variation within the sample. Repeat a run and inspect how much the result changes with execution settings or batch size. Test task quality separately with known answers, tool calls and file rewrites.

## Replaying a text

Build the example and select the checkpoint and expert placement settings used for the test. The following commands use one UTF-8 document with at least 3,073 token IDs after adding BOS. The tokenizer adds no chat template. Keep inputs and score files outside the repository. Each output row takes 1 MiB.

```sh
cargo build --release --locked --example precision
tool=target/release/examples/precision
work=$(mktemp -d)
git show 6909c4a:crates/moeon-core/src/gguf.rs > "$work/text"
"$tool" tokenize "$work/text" > "$work/all.ids"
head -n 3073 "$work/all.ids" > "$work/test.ids"
for mode in prefill decode
do
    "$tool" capture --ids "$work/test.ids" --mode "$mode" \
        --from 2688 --end 3072 --hot 166 --batch 16384 --out "$work/$mode.bin"
done
```

This saves 384 rows. The first is the prediction after consuming 2,689 tokens. The last predicts ID 3,073 using the preceding 3,072 tokens. Positions here are one-based. The extra ID supplies the final label and never enters the engine. Without that ID the comparator omits only the last loss term.

For an external reference, save the same positions in the same vocabulary order as little-endian FP32 scores before applying softmax. The binary format has no header. Confirm the model, token sequence, start position and row count independently. The following example measures the effect of batching with the two files just generated.

```sh
"$tool" compare --ids "$work/test.ids" --from 2688 \
    --reference "$work/decode.bin" --candidate "$work/prefill.bin" \
    --rows "$work/positions.csv"
```

Repeat the four input options together for each extra document. Use `--check-agreement` separately against each llama.cpp capture to require at least 99% top-1 agreement. For a speed change, replay identical settings against the unchanged moeon build and use `--exact` to require identical bits for every score. Also check the draft and live behavior under the [precision rule](../README.md#precision-rule).
