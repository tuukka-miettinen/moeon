# Performance notebook

moeon 0.0.1 is under development. The main question is how long a coding agent waits for the next usable answer. A raw matrix rate, a fixed-history replay and a generated tool call measure different things.

## First kernel pass

These are single observations on one RX 7900 XTX with a 283 W limit, a Ryzen 7 5700X, 96 GiB DDR4-3200 and ROCm 7.1. The model was the two-shard Uncensored MXFP4_MOE checkpoint, with 144 of 512 experts per routed layer cached on the GPU. The server used 32,768 positions, eight slots and a release build targeting Zen 3. No draft model was active. Model loading is excluded.

We ran the same external [chat benchmark client](https://github.com/tuukka-miettinen/Pyroclast/blob/linux-avx2/tools/bench.py) against both builds over loopback. The code check requests a single token after 1,058 fresh tokens. The longer cases use greedy sampling, low reasoning effort and a 512-token generation cap. The 4k and 16k cases use 289 and 1,165 filler records. Each measured request had zero prefix hits. The server's prefill clock starts at admission. Client time to first token (TTFT) also includes HTTP, tokenization and queue time.

| Fresh tokens | Initial TTFT | Tuned TTFT | Initial → tuned prompt tok/s | Initial → tuned generated tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 44 | 456 ms | 439 ms | — | 45.8 → 57.8 |
| 1,058 | 5.647 s | 1.351 s | 187.5 → 783.1 | — |
| 4,096 | 19.157 s | 2.694 s | 214.3 → 1,539.2 | 32.9 → 52.7 |
| 16,360 | 74.559 s | 11.856 s | 219.6 → 1,383.6 | 31.9 → 51.5 |

The initial server used 256-row chunks. The tuned server used 4,096 and a previously collected local expert histogram. The 4k answers had 374 and 421 output tokens. The 16k answers had 476 and 503. These are engineering checkpoints with multiple changes, different generated continuations and no error bars. The sampled junction peaks over the two runs were 85 and 82 °C. An earlier intermediate configuration hit the internal 90 °C stop during a long test. The next revision added earlier pacing for large dispatches.

### Where time went

| Cumulative changes | 4,096-token TTFT |
| --- | ---: |
| Initial vector kernels | 19.157 s |
| Tiled Q8 projections, 1,024 rows | 12.099 s |
| Grouped MXFP4 matrix kernels, 4,096 rows | 4.627 s |
| Device routing and overlapped transfers | 3.169 s |
| Split decode attention and histogram seeding | 3.140 s |
| Tiled prefill attention and revised pacing | 2.694 s |

The router uses the original floating-point gates. It sends back only ten choices and weights per row. A second HIP stream stages missing experts while attention and the shared feed-forward layer run. A separate staging area keeps the long-prompt working set from evicting every popular expert. The optional `MOEON_EXPERT_PROFILE` environment variable accepts a local NCEPROF1 histogram with 28 rows of 512 counts. The cache also adapts online.

The [RDNA 3 wave matrix instructions](https://gpuopen.com/learn/wmma_on_rdna3/) use half-precision operands and float accumulators during prefill. The stored weights retain the checkpoint's quantization. Rounding can affect a close token choice. Set `MOEON_REFERENCE=1` to skip matrix tiles when comparing with the vector path. The vector path still uses half-precision KV storage and split attention. A smoke test and a task check are both important.

| Isolated dispatch | Vector | Accelerated | Relative L2 error |
| --- | ---: | ---: | ---: |
| MXFP4 projections, groups of 16 | 2,744 µs | 357 µs | 0.000257 |
| Attention, one query after 30,720 positions | 745 µs | 35 µs | 0.000001 |
| Attention, 512 queries after 16,000 positions | 20,204 µs | 1,127 µs | 0.000245 |

Reproduce the isolated comparisons with `cargo run --release --example tiles` and `cargo run --release --example attention`. These short synthetic GPU microbenchmarks exclude model loading, traffic to host RAM and token sampling. Run them on an idle device with external temperature monitoring.

### Quiet operation

Run `MOEON_QUIET=1 moeon serve nemochonk --batch 2048 --cache-mib 512`. This spaces work based on sensor readings and fan RPM. It changes no hardware settings. Inspect `/stats` for sensor peaks, fan speed and time spent paused. If the driver exposes no fan tachometer the reported RPM is zero.

In a separate quiet trial with 64 generated tokens the 4,096-token prompt took 5.129 s to first token and generated at 22.7 tok/s. The subsequent two-client `python3 tools/agents.py --clients 2 --rows 32 --marker phase1` run took 3.83 s wall time. Both clients called the right tool, used its result and reused 114 tokens each. The combined run peaked at 53 °C edge, 68 °C junction, 68 °C memory and 829 RPM. These observations depend on the machine, ambient temperature and fan curve.
