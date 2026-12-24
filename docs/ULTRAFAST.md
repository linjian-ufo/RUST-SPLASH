# DFLASH3-NB execution paths in RUST-SPLASH

[中文详解](ULTRAFAST.zh-CN.md) · [Validation and measurements](../benchmarks/ultrafast.md) · [Build instructions](../README.md#build-and-run)

This change adapts six designs from [UltraFast-Embodied at revision 5822293](https://github.com/ultrafast-embodied/ultrafast-embodied/tree/582229304b28c576f6187780c3dbcff95a3f6b34). Four independent switches cover the six designs. The original GR00T controller and Lento planner use different targets, device layouts and precisions. Their throughput numbers do not predict performance for Qwen4 GGUF on a single NVIDIA GPU.

## Start the CUDA host

Rebuild the service and the CUDA library together. Keep the CUDA edition of `DFLASH3-NB.safetensors`, its `config.json` and `model.safetensors.index.json` in a dedicated directory. The index should map every tensor to that file. Keep ordinary DFlash2 separate. The server runs on Windows or Linux. Browser and API clients on macOS use the same GPU host.

The commands below select the Splash verification budget. The automatic policy can also use the 5/8-row tree with compatible NB weights. To keep NB when switching profiles, set each intended catalog entry’s `draft` field to that directory.

```powershell
.\dist\splash.exe serve --model 8 --draft-model ./DFLASH3-NB --drafter splash --host 127.0.0.1
```

```bash
./dist/splash serve --model 8 --draft-model ./DFLASH3-NB --drafter splash --host 127.0.0.1
```

An authenticated `GET /v1/stats` reports `DFLASH3-NB` in `drafter.checkpoint`. The algorithm family in `drafter.kind` can still say `dflash2`. The executable selects the checkpoint, tree policy and main model quantization separately. Suffix hybrid decoding keeps its previous path.

## What changed

### 1. A CUDA kernel for small verification inputs

The [VLA graph code](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/VLA/GR00T-N1.7/RTX-4090/src/native/graph.cu) replaces selected memory operations with GPU work while preserving dependencies. Each greedy round here has two small inputs. [One warp](../vendor/seppia/src/models/qwen4/kernels.cu) reads the current positions and preceding token IDs for per-layer embeddings (PLE) from mapped host memory and writes the device buffers in stream order. Without mapped storage the existing copies remain available.

### 2. Draft update and proposal

The [RUA draft](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/RUA/Lento-1.0/runtime/RUAInfer/ruainfer/models/ultrafast/draft.py) updates the draft from verified features and proposes the next tokens. [DFlash2::advance](../vendor/seppia/src/models/common/dflash2.cpp) now reads the verified features directly and runs both phases on the same stream. This removes an intermediate device copy and one graph launch on replay. The sampling seed, positions and active shortlist are updated before submission.

### 3. Repeated prompt lengths

The [RUA prefill policy](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/RUA/Lento-1.0/8x-A800-80GB/kernels/prefill/README.md) selects schedules by input shape. [The local prefill path](../vendor/seppia/src/models/qwen4/forward.cpp) considers exact lengths of 16 through 1,024 tokens at position zero, in one chunk, with mapped PLE, device embeddings, draft feature recording and graphs enabled. Host-backed experts disable this prompt graph to avoid reusing a changing expert layout.

Capture starts on the third occurrence. Up to two layouts stay resident per model. Inputs are written afresh every time. No answers are cached and no padding is added. Continuations, long context, images and audio retain their original prefill rules.

### 4. Fusion and result transfer

The [RUA fused kernels](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/RUA/Lento-1.0/8x-A800-80GB/kernels/decode/source/fused.cuh) reduce intermediate traffic. This port combines position and history staging in one kernel. It also places selection and greedy acceptance in the verification graph. The [verification loop](../vendor/seppia/src/models/qwen4/spec.cpp) reads the accepted count and emitted IDs from mapped memory only after stream synchronization. Sampling with positive temperature, active penalties or constraints keeps the existing verification path. The portable CUDA backend keeps its full-logit and pruned-head paths, along with its existing tree policy and per-request counters. It does not depend on the SEP-specific SM89 image.

### 5. CUDA Graph lifetime and fallback

Following [RUA's graph management](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/RUA/Lento-1.0/runtime/RUAInfer/ruainfer/models/ultrafast/graphs.py), [joint graphs](../vendor/seppia/src/models/common/dflash2.h) are keyed by committed rows, vocabulary tier and the address of verified features. Up to 24 entries are retained. The [verification graph key](../vendor/seppia/src/models/qwen4/internal.h) distinguishes mapped rounds. Unsupported capture falls back to the previous draft launches or eager prefill. Changing draft or context layout clears the affected prompt graphs.

### 6. Repeated images and ordered frame pairs

The [rolling cache](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/RUA/Lento-1.0/runtime/engine/rolling.py) highlights a hazard with identical placeholder tokens for different images. The [vision encoder](../vendor/seppia/src/models/qwen4/vision.cpp) compares dimensions, whether the input is a pair and every RGB byte in order. It reuses only the projected embedding. A changed question still goes through the language model.

The cache retains input pixels and projections in host RAM across requests to the loaded projector. It holds up to four entries and 32 MiB of payload in total. Oversized entries bypass it. Eviction or model unload releases the entries. There is no disk cache. The first visit incurs a copy and a video with entirely new frames may see no benefit. Use mask 7 to avoid retaining images.

### 7. Robot action generation

[GR00T's action interface](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/VLA/GR00T-N1.7/RTX-4090/src/BLOCK_INTERFACES.md) needs two camera views, robot state, noise, four denoising steps and an action head. The six Qwen4 chat profiles lack those weights and actuator interfaces. Robot control is outside this port. Tool-call tests check generated names and arguments only.

## Reproduce the check

Use a freshly loaded, idle vision profile with GPU-resident experts, mapped PLE, an enabled tree and CUDA Graph support. Close other clients. Run [the standard-library check](../tests/ultrafast.py) from the repository root with Python 3.10 or newer. It sends local requests to 127.0.0.1, tests different inputs of equal length and changes image colors before repeating them. It neither loads another model nor stops the server.

```sh
python tests/ultrafast.py --port 8080
```

If the server uses a custom credential file, supply its path with `--key-file`. On a Linux host use `python3` if needed. Start another server run with the environment variable `SEP_SPLASH_ULTRA` set to decimal `0`, then run the same check with `--mask 0`. The variable is read at model load. Remove it and restart to restore defaults. No recompilation is needed.

| Add this value | Path | Counters in `splash.ultrafast` |
| ---: | --- | --- |
| 1 | Joint draft graph | joint_hits, joint_captures, joint_fallbacks |
| 2 | Mapped greedy verification | mapped_rounds |
| 4 | Repeated short prompt shape | prefill_hits, prefill_captures, prefill_fallbacks |
| 8 | Exact visual reuse | image_hits, image_misses, image_bytes |

The default for eligible NB loads is 15. Other checkpoints use 0. A set bit allows an optimization. Counter deltas show actual use. For example, use `$env:SEP_SPLASH_ULTRA='7'` in PowerShell or `export SEP_SPLASH_ULTRA=7` in a POSIX shell to enable the first three paths.
