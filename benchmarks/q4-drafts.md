# Q4 draft comparison

[Project overview](../README.md) · [CSV with all 27 comparisons](q4-drafts.csv) · [中文交互表，下载后离线打开](https://github.com/linjian-ufo/RUST-SPLASH/raw/refs/heads/main/benchmarks/q4-drafts.zh-CN.html) · [Earlier six-profile benchmark](README.md)

On **December 22, 2026**, we compared three draft configurations with the same Qwen4-35B-A3B target on one NVIDIA GeForce RTX 4090 D 48 GB. Each configuration ran three times. The two suites accounted for **2,511 timed requests**.

- **Text** · Tree-DFlash2 reached **406.49 tok/s**, 0.46% above DFlash2. The difference was smaller than the variation between DFlash2 runs. The three text rates are close.
- **Simulated tool calls** · DFLASH3-NB reached **776.68 tok/s** and averaged **161.22 ms per response**, compared with 216.86 ms for DFlash2. The client waited about 26% less per response. The benchmark did not execute any external tools.

## Throughput by task

All rates are pooled decode tokens per second. Bold marks the highest observed rate in each row.

| Task | Requests per round | DFlash2 | DFLASH3-NB | Tree-DFlash2 |
| --- | ---: | ---: | ---: | ---: |
| All text | 114 | 404.62 | 405.05 | **406.49** |
| Standard 80 | 80 | 486.74 | 488.23 | **493.60** |
| Seppia 64 | 64 | 393.80 | **394.20** | 392.30 |
| Short prompts | 60 | 444.76 | 446.20 | **451.40** |
| Math | 10 | 701.40 | **717.86** | 715.07 |
| Code | 20 | 765.22 | 759.80 | **770.03** |
| Agent replay | 24 | 397.54 | 399.17 | **405.00** |
| Chinese writing | 10 | **256.49** | 256.29 | 251.13 |
| Simulated tools | 165 | 417.58 | **776.68** | 408.13 |

The 114 text requests include 60 short prompts (10 of them math), 20 HumanEval code prompts, 24 agent replays and 10 Chinese writing prompts. **Standard 80** combines short prompts and code. **Seppia 64** combines math, code, agent replay and writing. These two slices overlap. Adding them to the total would double count requests. Tool calls use a separate test set.

## Three rounds

Each row uses the same workload in each round. Rates are in tok/s. The pooled column combines token counts and time across all three rounds. End-to-end throughput includes the wait for the response to start.

| Task | Configuration | Round 1 | Round 2 | Round 3 | Pooled | End to end |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All text | DFlash2 | 401.85 | 407.51 | 404.51 | 404.62 | 356.22 |
| All text | DFLASH3-NB | 401.87 | 407.52 | 405.79 | 405.05 | 356.06 |
| All text | Tree-DFlash2 | 405.89 | 407.54 | 406.05 | **406.49** | 357.95 |
| Standard 80 | DFlash2 | 483.94 | 490.44 | 485.87 | 486.74 | 426.02 |
| Standard 80 | DFLASH3-NB | 483.71 | 490.31 | 490.73 | 488.23 | 426.01 |
| Standard 80 | Tree-DFlash2 | 492.67 | 495.24 | 492.90 | **493.60** | 432.05 |
| Seppia 64 | DFlash2 | 390.81 | 396.04 | 394.55 | 393.80 | 341.97 |
| Seppia 64 | DFLASH3-NB | 393.25 | 396.43 | 392.92 | **394.20** | 342.15 |
| Seppia 64 | Tree-DFlash2 | 391.64 | 393.11 | 392.15 | 392.30 | 340.79 |
| Short prompts | DFlash2 | 441.81 | 448.70 | 443.82 | 444.76 | 395.85 |
| Short prompts | DFLASH3-NB | 440.82 | 448.69 | 449.18 | 446.20 | 395.80 |
| Short prompts | Tree-DFlash2 | 450.82 | 452.80 | 450.59 | **451.40** | 401.83 |
| Math | DFlash2 | 695.67 | 699.84 | 708.81 | 701.40 | 586.11 |
| Math | DFLASH3-NB | 730.29 | 711.62 | 712.06 | **717.86** | 593.30 |
| Math | Tree-DFlash2 | 713.85 | 716.53 | 714.83 | 715.07 | 597.63 |
| Code | DFlash2 | 765.08 | 766.13 | 764.45 | 765.22 | 603.03 |
| Code | DFLASH3-NB | 766.55 | 756.20 | 756.74 | 759.80 | 599.44 |
| Code | Tree-DFlash2 | 765.59 | 773.64 | 770.90 | **770.03** | 607.18 |
| Agent replay | DFlash2 | 400.52 | 398.73 | 393.31 | 397.54 | 289.51 |
| Agent replay | DFLASH3-NB | 396.95 | 406.79 | 394.00 | 399.17 | 291.06 |
| Agent replay | Tree-DFlash2 | 404.79 | 405.09 | 405.13 | **405.00** | 289.94 |
| Chinese writing | DFlash2 | 252.91 | 258.50 | 258.14 | **256.49** | 251.30 |
| Chinese writing | DFLASH3-NB | 254.81 | 257.35 | 256.71 | 256.29 | 251.10 |
| Chinese writing | Tree-DFlash2 | 250.84 | 251.69 | 250.87 | 251.13 | 246.32 |
| Simulated tools | DFlash2 | 414.01 | 419.84 | 418.93 | 417.58 | 236.35 |
| Simulated tools | DFLASH3-NB | 780.76 | 775.65 | 773.66 | **776.68** | 317.94 |
| Simulated tools | Tree-DFlash2 | 407.24 | 408.84 | 408.32 | 408.13 | 233.57 |

## Time to first output and tool-call accuracy

| Draft configuration | Text median first chunk (ms) | Tool mean time (ms) | Tool median time (ms) | Exact tool calls / 495 | Matched subset (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFlash2 | 63.82 | 216.86 | 219.36 | 486 | 417.95 |
| DFLASH3-NB | 63.51 | 161.22 | 156.47 | 486 | 777.19 |
| Tree-DFlash2 | 63.21 | 220.24 | 221.47 | 489 | 408.63 |

An exact match requires the expected function names and parsed arguments in order. On the **486 requests** where all three configurations matched the expected calls, DFLASH3-NB retained its lead. No external tool ran. Timing ends when the local API returns the response.

Text can differ even at temperature zero. All three generated identical text and reasoning on **66 of 342** aligned requests, as measured by the streamed output hashes. The throughput results include every timed response. They do not measure answer quality.

## What changed between configurations

| Configuration | Draft checkpoint | Verification | Server options after `serve --model 8` |
| --- | --- | --- | --- |
| DFlash2 | Original DFlash2 | Splash calibration, 4/6/8 rows | `--drafter splash --draft-model <DFlash2-dir>` |
| DFLASH3-NB | Indexed DFLASH3-NB | Same Splash calibration | `--drafter splash --draft-model <DFLASH3-NB-dir>` |
| Tree-DFlash2 | Same weights as DFlash2 | Seppia 5/8-row policy | `--drafter tree-dflash2 --draft-tokens 7 --draft-model <DFlash2-dir>` |

Each directory contains `config.json` and either `model.safetensors` or `model.safetensors.index.json` with all referenced files. The NB index selected `DFLASH3-NB.safetensors`. Replace the placeholders with your own directories. Use the [normal launch instructions](../README.md#build-and-run) and add `--max-context 512K --prefill-chunk 8192` on a host with sufficient memory. The table shows equivalent CLI settings. The measured runs selected the draft directories through the model catalog.

Both Splash baselines already use tree verification. Changing to Tree-DFlash2 changes how the candidates are ranked and how many rows the target verifies. Check `drafter.tree_policy` and `last_request.tree_histogram` in `GET /v1/stats` to see the active policy and actual row counts.

### Text verification counters

| Configuration | 4 rows | 5 rows | 6 rows | 8 rows | Rounds with branches | CUDA graph replays |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash2 | 5,303 | 0 | 7,587 | 12,675 | 20,564 | 25,556 |
| DFLASH3-NB | 5,558 | 0 | 7,228 | 12,725 | 20,897 | 25,502 |
| Tree-DFlash2 | 0 | 0 | 0 | 24,699 | 21,489 | 24,696 |

Tree-DFlash2 selected eight rows for every measured text verification round. Separate sampling checks exercised both five and eight rows. Those checks are excluded from the speeds above.

## Measurement conditions

- **Hardware and software** · Windows, CUDA 13.5, driver 621.24, one RTX 4090 D 48 GB. Every measurement used the same local RUST-SPLASH executable and CUDA library. The public build was checked separately. These numbers describe the Windows benchmark run.
- **Target** · Profile 8, Qwen4-35B-A3B AD-IQ4_XS. Q4 identifies the checkpoint family. The runtime reported mixed precision with FP8 dense weights, Q5_K experts and FP8 KV cache. Vision was loaded. No experts were offloaded. The 524,288-token context limit is capacity. Input lengths varied.
- **Draft settings** · Seven draft tokens, block size 8, selector top-k 16, width 4, tree temperature 1.25 and depth decay 0.95. Sampling temperature was zero. The prefill chunk size was 8,192.
- **Order** · One request at a time. Each suite rotated the configurations in order A/B/C, B/C/A and C/A/B, where A is DFlash2, B is DFLASH3-NB and C is Tree-DFlash2. Each run loaded the model and warmed up on two prompts. Timings exclude model loading, warm-ups and gaps between requests.
- **Text** · 114 streamed requests per configuration per round. The first 80 had zero prompt-cache reuse. Agent cases replayed the same fixed conversation histories. Prompt token counts and reused token counts matched across configurations and rounds. Writing used up to 512 tokens with thinking disabled.
- **Tools** · 165 non-streaming chat requests per configuration per round, using identical tool definitions, prompts and per-case seeds, with thinking disabled and a 194-token cap. The API generated tool calls only.
- **Decode throughput** · Subtract one token per request from total output tokens and divide by the total decode interval. Text uses the first through last nonempty streamed chunks, including reasoning. Tools use server-reported decode time. Compare configurations within each suite.
- **End-to-end throughput** · Divide total generated tokens by total client request time. The CSV includes both time totals in seconds so the pooled rates can be recomputed.

The [numeric CSV](q4-drafts.csv) contains aggregate counts and timings. Checkpoints and the underlying prompts and responses are omitted.
