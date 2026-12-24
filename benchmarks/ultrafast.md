# RUST-SPLASH · DFLASH3-NB runtime verification

[Implementation](../docs/ULTRAFAST.md) · [七项技术移植详解](../docs/ULTRAFAST.zh-CN.md) · [Counter data](ultrafast.csv)

The Windows tests used an RTX 4090 D 48 GiB with a portable CUDA build. We kept the six Qwen4 profiles, their original GGUF files and matching projectors, FP8 KV, a 524,288-token context limit and the indexed DFLASH3-NB checkpoint. The table reports observed events on this backend. These are functional checks. For the separate SM89 implementation, see [SEP-SPLASH measurements](https://github.com/linjian-ufo/SEP-SPLASH/blob/main/benchmarks/ultrafast.md).

## Six installed profiles

Each profile ran 17 requests with the Splash policy. Two text/code prompts exercised generation. Eight prompts of equal length alternated the requested answer between red and blue. Four image prompts changed and then repeated the fixture. Three additional requests sampled at temperature 0.6 with seed 127. The named colors were checked in the text and image answers. No requests failed in these completed runs.

| Profile | Target | Joint graph replays | Mapped greedy rounds | Short prefill replays | Image hits / misses |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 | AtomicChat AD-IQ4_XS | 207 | 131 | 5 | 2 / 2 |
| 1 | SC117 UD-Q8_K_XL | 192 | 118 | 5 | 2 / 2 |
| 2 | Linjian Defense-Offense Q8_K_XL | 225 | 126 | 5 | 2 / 2 |
| 6 | AtomicChat Q8_0 | 227 | 139 | 5 | 2 / 2 |
| 7 | Linjian Uncensored Q8_0 | 216 | 131 | 5 | 2 / 2 |
| 9 | AtomicChat newer Q8_0 | 227 | 139 | 5 | 2 / 2 |

None of the six runs reported joint or prompt capture fallback. The first cold start for profile 2 exceeded the test harness wait window. A retry with a longer readiness wait completed without changing the model or inference settings. Counts can vary with prompt content, hardware and the online policy.

## Profile 8 controls

- **Before and after.** With the tree fixed to eight rows, 31 matched requests per version included 16 mixed prompts, eight equal-length text prompts, four images and three seeded sampling requests. All 31 matched on prompt length, reused tokens, generated length, speculative rounds and output digest. The test does not imply identical outputs under adaptive calibration.
- **Automatic tree.** With the same NB checkpoint and automatic tree selection, the model reported the Seppia strategy and used all four new paths. The existing separate Windows NB launcher also selected the NB checkpoint and exercised all four paths.
- **Negative controls.** The NB checkpoint with `SEP_SPLASH_ULTRA=0` and ordinary DFlash2 weights with the automatic 5/8-row tree each recorded zero hits for the four paths.
- **Architecture coverage.** The Windows library contains SM80, SM86, SM89, SM90, SM100, SM120 and compute 80 PTX. Tests covered 13 synthetic dispatch profiles and 12 CPU/CUDA tree comparisons. Physical GPU checks here used SM89 only. The short prompt graph is skipped when experts are host-backed.

To check a fresh server, run [tests/ultrafast.py](../tests/ultrafast.py). It uses generated fixtures and compares counter changes, so it does not require access to the original mixed prompt corpus. Run the negative control with mask zero as described in the [setup notes](../docs/ULTRAFAST.md#reproduce-the-check).
