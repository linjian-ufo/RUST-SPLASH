# NVIDIA GPU support on Windows and Linux

[Return to RUST-SPLASH](../README.md) · [Build prerequisites](../README.md#build-and-run) · [Recorded video](VIDEO.md) · [Live streams](LIVE.md)

## Find your GPU

RUST-SPLASH uses one NVIDIA GPU per engine process. Choose a build by CUDA **compute capability**, which identifies the instruction set. Check the [NVIDIA GPU table](https://developer.nvidia.com/cuda/gpus) or use the command below. Two cards with the same compute capability can have different amounts of memory.

```powershell
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free,driver_version --format=csv
```

| Compute capability | Examples | Default native code | Optional single-target flag |
| --- | --- | --- | --- |
| 8.0 | A100, A30 | `sm_80` | `-CudaArch 80` |
| 8.6 | GeForce RTX 3060 to 3090 Ti, RTX A2000 to A6000, A10, A40 | `sm_86` | `-CudaArch 86` |
| 8.9 | GeForce RTX 4060 to 4090, 4090 D, RTX 6000 Ada, L4, L40S | `sm_89` | `-CudaArch 89` |
| 9.0 | H100, H200 | `sm_90` | `-CudaArch 90` |
| 10.0 | B200 | `sm_100` | `-CudaArch 100` |
| 12.0 | GeForce RTX 5060 to 5090, RTX PRO 6000 Blackwell | `sm_120` | `-CudaArch 120` |

These are build targets. A working Windows or Linux x86-64 NVIDIA driver, CUDA runtime support and enough memory for the workload are also required. The project has no AMD, Intel, Vulkan or CPU-only inference backend. The default target list starts at compute capability 8.0. GeForce RTX 20 cards use an older architecture.

## Choose a build

On Linux use the [Linux setup](PLATFORMS.md#build-on-linux). Run `python3 tools/build_linux.py` for all default targets or add `--cuda-arch 86,89,120` for selected cards. Use `./dist/splash gpu` to verify the active device. The PowerShell commands below apply to Windows.

Run **one** of the following commands at the checkout root. The first produces a portable DLL for the targets above. The others trade hardware coverage for shorter builds and smaller binaries.

```powershell
# Default portable build
pwsh -NoProfile -File .\tools\build.ps1 -Jobs 6

# Only compute capability 8.6, for example RTX 3060 or RTX 3090
pwsh -NoProfile -File .\tools\build.ps1 -Jobs 6 -CudaArch 86

# Native kernels for all three GeForce generations
pwsh -NoProfile -File .\tools\build.ps1 -Jobs 6 -CudaArch '86,89,120'
```

A custom list also accepts dotted values such as `'8.6,8.9,12.0'`. The script checks the targets against the bundled compiler. Run the build without `-CudaArch` or pass `-CudaArch portable` to restore the default list. The existing `dist/models.json` stays in place. Stop any running instance using that checkout before staging. Use `-NoStage` to compile and test separately.

The build uses the pinned CUDA 13.5 Update 1 SDK. If an older SDK cache lacks the code listing tool, run `python -X utf8 tools/fetch_cuda.py` before building offline. Direct CMake builds can override [`CMAKE_CUDA_ARCHITECTURES`](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html).

The portable build includes native kernels for six architectures and a `compute_80` PTX fallback. Custom builds keep PTX for the lowest selected target. The CUDA driver can compile compatible PTX on demand. First use may take longer. Specialized Blackwell kernels require the relevant hardware features. See [NVIDIA's compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html) and [Seppia's runtime selection](../vendor/seppia/src/gpu/profile.cpp).

## Verify the installation

```powershell
.\dist\splash.exe gpu
```

Run this before configuring a model or key. It loads the CUDA DLL, launches a small kernel, copies back 32 results and verifies every value. It reports the selected device, compute capability, total VRAM, build targets and kernel compilation target. A compatible binary or PTX fallback can produce a different kernel target from the device's compute capability. This check uses no model weights. After configuring your model and key, run `.\dist\splash.exe doctor` and [send an inference request](../README.md#4-test-the-api).

If the GPU check fails, check the driver and make sure the executable, `splash_cuda.dll` and `cublasLt64_13.dll` are in the same runtime directory. After a custom build for a newer card, rebuild with `-CudaArch portable` before moving to an older card.

## Start with less VRAM

Begin with an 8K text window and a compatible low-bit checkpoint. The following example assumes that profile `8` is configured and the [local key](../README.md#3-create-a-local-api-key-and-start-the-engine) is ready. The 6 GiB budget leaves some headroom on an otherwise free 8 GiB card. Check actual free memory before loading.

```powershell
.\dist\splash.exe serve --model 8 --host 127.0.0.1 --max-context 8K --prefill-chunk 512 --max-memory 6G --language-only --no-draft
```

If you have more free memory and both optional weights, try vision and DFlash2 together.

```powershell
.\dist\splash.exe serve --model 8 --host 127.0.0.1 --max-context 8K --prefill-chunk 512 --max-memory 10G
```

- `--max-memory` guides weight placement and workspace planning. Driver allocations, temporary buffers and other applications can bring total memory use above this value. Leave space for the desktop and media tools.
- For compatible Qwen4 MoE weights, the [loader](../vendor/seppia/src/models/qwen4/load.cpp) can keep experts in system RAM. It needs enough available host memory for the offloaded weights and may need page-locked memory. Transfers can reduce token throughput. A smaller quantization may help.
- `--no-draft` skips the draft checkpoint across model switches for this process. `--language-only` skips vision. Neither flag changes the catalog. Remove one flag at a time to restore DFlash2 or vision, then raise context or prefill size gradually.
- Long prompts, video, larger batches of prompt tokens and higher-precision weights use more memory. A successful kernel check does not guarantee that a particular model will fit at 512K. Video decoding and live preview also depend on the available codecs. CPU preview encoding is available in [live settings](LIVE.md#choose-an-input).

## Validation

[The benchmark tables](../benchmarks/README.md) and [commentary measurements](COMMENTARY.md) are from the RTX 4090 D 48 GB workstation. They describe their recorded configurations. They do not predict performance on other cards.

### What we checked

We tested the portable build on **one RTX 4090 D 48 GB** with Windows driver 621.24 and CUDA 13.5 Update 1. The following checks used profile 8 (AD-IQ4_XS) with a prefill chunk of 512. All three configurations answered a short arithmetic question and generated a Python function.

| Engine memory budget | Context limit | Enabled features | Additional checks |
| --- | ---: | --- | --- |
| 6 GiB | 8K | Text only | Confirmed the projector and drafter were disabled |
| 10 GiB | 8K | Vision and DFlash2 | Confirmed both were active in runtime statistics |
| 12 GiB | 512K | Vision and DFlash2 | Ordered video frames, mixed images and video, continuous commentary and live ingest |

The memory settings describe the engine budget on a 48 GB card. These runs used short prompts and clips. They do not establish peak memory use or a full 512K prompt on a small card.

- The CUDA check passed with native execution and with forced PTX compilation. A separate `sm_86` build ran on the same compute 8.9 GPU with PTX compilation disabled.
- We verified MP4, MOV, MKV and WebM input. The VP9 test exercises NVDEC with host scaling for systems where FFmpeg cannot use `scale_cuda`. With FFmpeg and FFprobe on `PATH`, run `cargo test --release vp9_nvdec_host_scaling -- --ignored`.
- The [host-side dispatch test](../native/test_gpu_profiles.cpp) exercises Seppia's selection logic with 13 synthetic configurations. It checks text and vision settings and rejects unsupported block-scaled operations. No other physical GPU was used.

### Build checks

The build runs [CPU checks for target selection](../tests/test_cuda_targets.py), verifies that the requested native and PTX images are present in the DLL, and runs the PLE, draft and temporal video tests on the local GPU. To check target selection alone, run `python -B -X utf8 tests/test_cuda_targets.py`. For a native cross-build without launching kernels on this host, prepare the SDK and use `pwsh -NoProfile -File .\tools\build-native.ps1 -CudaArch 120 -BuildName check-120`. Run hardware checks on the destination GPU before relying on that build.
