# RUST-SPLASH benchmark results

[Project overview](../README.md) · [Q4 draft comparison, three rounds](q4-drafts.md) · [Six-profile numeric results](results.csv)

## Six profiles against Seppia

These measurements come from the Windows Rust + CUDA benchmark completed on December 14, 2026. They cover six Qwen4-35B-A3B weight sets on one NVIDIA GeForce RTX 4090 D 48 GB with driver 621.24. Each row compares the same weights and prompts across the two engines. Profile numbers distinguish different checkpoints that share a quantization label. The results describe the local build used for the benchmark, before the English interface and example paths were prepared.

## General and code tasks

All rates below are generated tokens per second. The first four columns of speeds separate the two task groups. The last two include time spent processing the request before generation.

| Profile | Seppia general | Rust general | Seppia code | Rust code | Seppia end to end | Rust end to end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 314.76 | 321.25 | 517.31 | 514.26 | 284.98 | 291.91 |
| 2 | 319.33 | 322.84 | 508.35 | 526.06 | 286.50 | 293.17 |
| 6 | 318.18 | 329.96 | 534.87 | 546.36 | 289.88 | 302.44 |
| 7 | 319.18 | 326.60 | 532.76 | 527.15 | 293.60 | 300.45 |
| 8 | 415.89 | 441.68 | 728.10 | 750.31 | 402.08 | 421.79 |
| 9 | 316.17 | 330.49 | 537.72 | 549.41 | 288.76 | 302.63 |

The mixed suite was faster on all six profiles. On code alone, profiles 1 and 7 were slower by 0.59% and 1.05%, respectively. Profile 8 had the best overall result at 482.37 tok/s and the highest code rate at 750.31 tok/s.

## How the comparison was measured

- Two rounds per profile and engine. Each round included two warm-ups followed by 60 general tasks and 20 code tasks. This gives 160 timed requests per engine per profile, or 1,920 timed requests overall. Engine order was reversed for each profile in the second round.
- One model loaded at a time, with a 524,288-token context window, FP8 KV cache, DFlash2 and vision enabled. No cached prompt tokens were reused in the timed suite. The Rust prefill chunk was 8,192 tokens on profile 8 and 16,384 on the other profiles.
- Temperature was zero. Each engine kept its default reasoning behavior. The client included streamed reasoning in its timings and capped responses at 256 or 384 tokens depending on the case.
- Decode throughput divides the sum of output tokens minus one per request by the sum of the intervals between the first and last nonempty streamed chunks. End-to-end throughput divides total output tokens by total request time, including the wait for the first chunk. Both exclude model loading, warm-ups and gaps between requests.
- Relative change is `100 × (Rust rate / Seppia rate − 1)`. The mixed result pools tokens and elapsed time across requests. It is not an arithmetic mean of the general and code rates.

## Output differences and uncertainty

Even at temperature zero the two engines can generate different text and lengths. The last column recalculates the change using just the pairs with identical output hashes. These subsets are small for some profiles and favor tasks where the engines agree. Speed does not establish answer quality.

| Profile | Mixed decode change | 95% bootstrap interval | Identical outputs out of 160 | Change on identical outputs |
| --- | ---: | ---: | ---: | ---: |
| 1 | +1.70% | +0.28% to +3.20% | 59 | -0.40% |
| 2 | +1.47% | +0.06% to +2.90% | 67 | +1.11% |
| 6 | +3.50% | +1.82% to +5.25% | 79 | +2.88% |
| 7 | +1.84% | +0.52% to +3.36% | 87 | +1.09% |
| 8 | +5.71% | +3.60% to +7.73% | 31 | +2.48% |
| 9 | +4.22% | +2.59% to +5.95% | 80 | +3.92% |

The interval uses 3,000 paired bootstrap samples, with seed 1297. Each sample draws 60 general and 20 code prompt IDs with replacement, keeping both repetitions of each selected ID together. The interval reflects prompt variation on this system. It does not capture hardware or driver variation.

## Long context and vision

The main benchmark above used short prompts. A separate test used 524,023 input tokens and 256 output tokens. Each cell below is one observation of the time from request submission to the first nonempty chunk, including tokenization, scheduling, prefill and local transport. Lower is better.

| Profile | Seppia, seconds | RUST-SPLASH, seconds |
| --- | ---: | ---: |
| 1 | 88.18 | 61.90 |
| 2 | 87.00 | 61.90 |
| 6 | 83.56 | 58.07 |
| 7 | 86.93 | 62.88 |
| 8 | 48.65 | 46.20 |
| 9 | 83.38 | 58.42 |

All six RUST-SPLASH profiles also passed two individual image checks each. A separate capacity test used 524,280 input tokens including images and eight output tokens, reaching 524,288 total on every profile. This checks capacity only. The small image sample cannot establish general vision accuracy.

Only aggregate results are included. The CSV uses plain numeric values with percentage changes in percentage units. The profile labels and prefill settings let readers distinguish runs without needing local checkpoint paths.
