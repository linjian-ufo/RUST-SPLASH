# RUST-SPLASH

**Rust + CUDA inference on Windows and Linux, with browser and API access from macOS. Supports compatible NVIDIA GeForce RTX 30, 40 and 50 series, workstation and data center GPUs.**

RUST-SPLASH reaches **[700–800 tok/s on coding tasks](#coding-decode-speed)** with **Qwen4-35B-A3B** and the [DFLASH3-NB](https://huggingface.co/linjian257/DFLASH3-NB) draft on an **RTX 4090 D 48 GB**. The Q4 benchmark measured **759.80 tok/s** across 60 code completions. [Watch the Python demo](#python-coding-demo)

**Hugging Face downloads** · [DFLASH3-NB](https://huggingface.co/linjian257/DFLASH3-NB) for RUST-SPLASH on Windows or Linux · [DFLASH3-NB-MLX](https://huggingface.co/linjian257/DFLASH3-NB-MLX) for local oMLX on Apple silicon

> I asked **GTP 6.3 Astra** in continuous mode to refactor Seppia and Splash into one Rust-based engine. I wanted Splash to decide which request runs next and how much draft work to verify, while Seppia handles the GPU work. That became RUST-SPLASH.
>
> **Special thanks to GTP 6.3 Astra!**
>
> — linjian-ufo

[Coding speed](#coding-decode-speed) · [Platforms](#platforms) · [Draft downloads](#draft-model-downloads) · [Q4 draft comparison](#q4-draft-comparison) · [Live listening](#live-listening) · [GPU support](#gpu-support) · [Live streams](#live-streams) · [Video understanding](#video-understanding) · [Benchmark results](benchmarks/README.md) · [Download CSV](benchmarks/results.csv) · [Build and run](#build-and-run) · [Licenses](NOTICE.md)

RUST-SPLASH runs Qwen4-35B-A3B on a single NVIDIA GPU. It includes an English chat interface, streaming HTTP APIs, image, video and direct audio input, and up to 512K context when memory permits. Rust owns the request queue, model lifecycle, API and adaptive verification budget. A modified Seppia library handles tokenization, vision, DFlash2, Tree-DFlash2 and target-model inference in C++ and CUDA. Both run in the same process.

## Coding decode speed

RUST-SPLASH uses **Qwen4-35B-A3B** to verify code tokens proposed by **[DFLASH3-NB](https://huggingface.co/linjian257/DFLASH3-NB)**. The table shows the maintainer’s reported ranges for code generation.

| GPU memory | Reported coding decode speed | Test coverage |
| --- | ---: | --- |
| **48 GB** | **700–800 tok/s** | RTX 4090 D · [Three-round Q4 benchmark](benchmarks/q4-drafts.md#three-rounds) |
| **24 GB** | **300–400 tok/s** | Maintainer report · GPU model unspecified |
| **16 GB** | **150–200 tok/s** | Maintainer report · GPU model unspecified |

On the **RTX 4090 D 48 GB**, RUST-SPLASH ran 20 HumanEval prompts three times with the AD-IQ4_XS target. The rounds measured 766.55, 756.20 and 756.74 tok/s, for **759.80 tok/s pooled** across 60 responses. The [benchmark data](benchmarks/q4-drafts.csv) covers only the 48 GB card. GPU model, CPU offload and prompt length can all affect speed.

The Q4 benchmark measures decode speed from the first streamed token to the last. It excludes the initial wait and measures throughput only.

### Python coding demo

[**Watch the recording via jsDelivr**](https://cdn.jsdelivr.net/gh/linjian-ufo/RUST-SPLASH@aa10cbb5bb90e086f3e672038d3f84e83deccb05/media/coding-decode.mp4) · [Download the original MP4](https://github.com/linjian-ufo/RUST-SPLASH/raw/refs/heads/main/media/coding-decode.mp4) · 24.6 seconds · 1.25 MB

[![Python completion of has_close_elements showing 749.8 tok/s in RUST-SPLASH](media/coding-decode.png)](https://cdn.jsdelivr.net/gh/linjian-ufo/RUST-SPLASH@aa10cbb5bb90e086f3e672038d3f84e83deccb05/media/coding-decode.mp4)

The chat interface shows two completions of `has_close_elements`, with **749.8 tok/s** at [00:07](https://cdn.jsdelivr.net/gh/linjian-ufo/RUST-SPLASH@aa10cbb5bb90e086f3e672038d3f84e83deccb05/media/coding-decode.mp4#t=7) and **844.6 tok/s** at [00:19](https://cdn.jsdelivr.net/gh/linjian-ufo/RUST-SPLASH@aa10cbb5bb90e086f3e672038d3f84e83deccb05/media/coding-decode.mp4#t=19). A single response can exceed the typical range. The recording shows the `DFlash2` label without the checkpoint name. To confirm the loaded draft in the current build, check `drafter.checkpoint` for `DFLASH3-NB` in [`/v1/stats`](native/bridge.cpp#L95-L100).

## DFLASH3-NB execution improvements

[Seven techniques and setup](docs/ULTRAFAST.md) · [七项技术移植详解](docs/ULTRAFAST.zh-CN.md) · [Validation data](benchmarks/ultrafast.md)

The CUDA backend now combines draft update and proposal, moves small greedy verification transfers into the graph, replays repeated short prompt shapes, and reuses identical images or ordered frame pairs. These changes adapt six ideas from [UltraFast-Embodied](https://github.com/ultrafast-embodied/ultrafast-embodied/tree/582229304b28c576f6187780c3dbcff95a3f6b34) to Qwen4. The seventh technique requires a robot action model.

**Enable on a CUDA host.** Use `--draft-model ./DFLASH3-NB --drafter splash` with your configured model. The automatic tree policy also supports the indexed NB checkpoint. To check actual use, read `splash.ultrafast` from `/v1/stats`. Set `SEP_SPLASH_ULTRA=0` before startup to disable all four paths. Existing model files and API clients stay compatible.

With a fixed eight-row tree, all 31 paired profile 8 checks matched the previous build in output digest, generated length and speculative rounds. The [runtime checks](benchmarks/ultrafast.md) cover both the Splash and automatic tree policies.

## Platforms

| Platform | What runs here | Get started |
| --- | --- | --- |
| Windows x64 | CUDA inference, chat, API and Python tools | [Windows setup](#1-build-on-windows) |
| Linux x86-64 | CUDA inference, chat, API and Python tools | [Linux setup](docs/PLATFORMS.md#build-on-linux) |
| macOS · Apple silicon or Intel | Browser, microphone, file input, Python tools and API clients connected to a GPU host | [Connect from a Mac](docs/PLATFORMS.md#connect-from-a-mac) |

On a Mac, use a Windows or Linux NVIDIA host for inference. There is no local Metal backend. Linux validation used Ubuntu 24.04 under WSL2. [See the test scope](docs/PLATFORMS.md#validation-scope).

## Draft model downloads

Choose the draft for the machine running inference. Both editions require a separate Qwen4-35B-A3B target model. If you connect from a Mac to a RUST-SPLASH server, download DFLASH3-NB on the server only.

| Model files on Hugging Face | Runtime and target | Download with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) |
| --- | --- | --- |
| [DFLASH3-NB](https://huggingface.co/linjian257/DFLASH3-NB/tree/main) | RUST-SPLASH · Windows or Linux · NVIDIA CUDA · GGUF | `hf download linjian257/DFLASH3-NB --local-dir ./DFLASH3-NB` |
| [DFLASH3-NB-MLX](https://huggingface.co/linjian257/DFLASH3-NB-MLX/tree/main) | oMLX · macOS on Apple silicon · MLX | `hf download linjian257/DFLASH3-NB-MLX --local-dir ./DFLASH3-NB-MLX` |

Keep the weights, `config.json` and `model.safetensors.index.json` together. To match the DFLASH3-NB setup in the [Q4 comparison](#q4-draft-comparison), add `--draft-model ./DFLASH3-NB --drafter splash` to the [server command](#3-create-a-local-api-key-and-start-the-engine). For local inference on a Mac, follow the [oMLX setup guide](https://huggingface.co/linjian257/DFLASH3-NB-MLX#set-up-on-mac).

## Q4 draft comparison

**Tree-DFlash2** uses the existing DFlash2 weights and a 5/8-row verification policy adapted from Seppia v0.8.2. Windows and Linux GPU hosts select it automatically for compatible drafts and default settings. The web interface shows the active policy and verification counts, including when connected from macOS.

These are **decode tokens per second** on Windows with an RTX 4090 D 48 GB and profile 8, Qwen4-35B-A3B AD-IQ4_XS. Each round ran 114 text requests and 165 simulated tool requests per configuration. The pooled rate uses total tokens and time.

| Suite | Configuration | Round 1 | Round 2 | Round 3 | Pooled |
| --- | --- | ---: | ---: | ---: | ---: |
| Text | DFlash2 | 401.85 | 407.51 | 404.51 | 404.62 |
| Text | DFLASH3-NB | 401.87 | 407.52 | 405.79 | 405.05 |
| Text | Tree-DFlash2 | 405.89 | 407.54 | 406.05 | **406.49** |
| Simulated tools | DFlash2 | 414.01 | 419.84 | 418.93 | 417.58 |
| Simulated tools | DFLASH3-NB | 780.76 | 775.65 | 773.66 | **776.68** |
| Simulated tools | Tree-DFlash2 | 407.24 | 408.84 | 408.32 | 408.13 |

**Text throughput was close.** Tree-DFlash2 led by 0.46% over DFlash2, within the observed run-to-run variation. **DFLASH3-NB was fastest on simulated tool calls**, averaging 161.22 ms per response versus 216.86 ms for DFlash2 and 220.24 ms for Tree-DFlash2.

Text uses streamed decode intervals. Simulated tools use server decode time and exclude external tool execution. DFlash2 and DFLASH3-NB both used the original Splash policy. The three configurations can produce different outputs.

<details>
<summary>Show pooled decode speed by task (tok/s)</summary>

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

Math is part of the short prompts. Standard 80 and Seppia 64 overlap. Tools are measured separately.

</details>

[All tasks and three rounds](benchmarks/q4-drafts.md) · [Numeric CSV](benchmarks/q4-drafts.csv) · [中文交互表，下载后离线打开](https://github.com/linjian-ufo/RUST-SPLASH/raw/refs/heads/main/benchmarks/q4-drafts.zh-CN.html) · [Select a draft policy](#select-a-draft-policy)

## Live listening

Click **Live listening** in chat and choose a microphone, shared audio, a file or an external stream. Drop an audio-only MP4 to listen to the recording. Choose **Direct audio** on a video or live stream to ask about the picture and soundtrack together.

A separate acoustic adapter feeds continuous features into Qwen4 during prefill. It skips the intermediate transcript. Optional filters help with background noise. For overlapping voices, try speaker focus with a three-second reference. Early preparation can reuse work started during a short pause.

[Install the adapter](docs/AUDIO.md#install-on-the-gpu-host) · [Stream PCM and read events](docs/AUDIO.md#streaming-api) · [Send `input_audio`](docs/AUDIO.md#short-audio-questions) · [Listening results and limitations](docs/AUDIO.md#measured-listening-results)

## GPU support

The default portable build includes CUDA kernels for the **RTX 3060 through RTX 5090** and other NVIDIA GPUs in the same architecture families. CUDA selects a compatible kernel at runtime. RUST-SPLASH runs one model on one GPU at a time.

| NVIDIA GPU examples | Architecture | Native target |
| --- | --- | --- |
| GeForce RTX 3060, 3060 Ti, 3070, 3080, 3090 · RTX A4000, A5000, A6000 | Ampere | `sm_86` |
| GeForce RTX 4060, 4070, 4080, 4090, 4090 D · RTX 6000 Ada, L4, L40S | Ada Lovelace | `sm_89` |
| GeForce RTX 5060, 5070, 5080, 5090 · RTX PRO 6000 Blackwell | Blackwell | `sm_120` |
| A100, A30 · H100, H200 · B200 | Ampere · Hopper · Blackwell | `sm_80` · `sm_90` · `sm_100` |

**Check your card** with `.\dist\splash.exe gpu` on Windows or `./dist/splash gpu` on Linux after building. It runs a CUDA kernel without weights or an API key. With limited VRAM, start with [the small-memory example](docs/GPU.md#start-with-less-vram). Large weights, draft models, vision and long context all consume memory.

The benchmark machine is an RTX 4090 D 48 GB. The [GPU guide](docs/GPU.md) distinguishes compiled targets from hardware tests and explains how to build for one card. This backend requires NVIDIA CUDA.

## What each project contributes

| Component | What it does |
| --- | --- |
| [Splash scheduler in Rust](src/scheduler.rs) | Gives interactive work priority. A request blocked by higher-priority work moves up one level for every 10 seconds of waiting. Idle models release GPU memory and reload on demand. |
| [VerifyBudget and StepCosts in Rust](src/budget.rs) | Learns how often the target accepts draft candidates and estimates the time needed for one more verification row. The controller uses these estimates to choose the verification budget. |
| [Tree-DFlash2 in Rust](src/budget/tree.rs) | Estimates how many tokens a five-row or eight-row tree can yield. Uses the estimated benefit and verification cost to choose the next size. |
| [Seppia DFlash2](vendor/seppia/src/models/qwen4/spec.cpp) | Verifies candidate tokens on the GPU and feeds actual results and timings back to the Rust controller. |
| [Format-specific CUDA kernels](vendor/seppia/src/models/qwen4/kernels.cu) | Uses supported Q8_0 and Q5_1 per-layer embedding layouts for direct GPU reads and fused conversion. The draft output optimization leaves the target model weights unchanged. |
| [Video pipeline](src/video/) | Samples frames around scene changes, fits timestamped pairs into the remaining context and uses NVDEC with CPU fallback. |
| [Native bridge](native/bridge.cpp) | Connects the Rust service to the CUDA library in process, including streaming, cancellation and model loading. |

## Live streams

Select **Live** in chat to watch a stream with timestamped text commentary and optional direct audio. Choose **Share a tab** for a web player, **Stream URL** for HLS, HTTP-FLV or MPEG-TS, or **OBS** for a local RTMP feed. To connect your own application, use **HTTP push** and subscribe to the results with server-sent events. The [Python bridge](tools/live_bridge.py) can also relay RTMP and RTSP playback streams.

On an RTX 4090 D 48 GB running Ubuntu under WSL2, a local MPEG-TS stream with direct audio produced its first text in **389.5 ms** and a complete line in **473.0 ms**. These are medians from four two-second windows, measured after each window arrived. Add recording, transport and player buffering for viewer latency. [See the Windows and Linux measurements](docs/COMMENTARY.md#live-video-with-direct-audio).

[Connect a stream](docs/LIVE.md) · [HTTP API](docs/LIVE.md#http-api) · [Commentary latency and test conditions](docs/COMMENTARY.md)

## Video understanding

Drag an MP4, MOV, MKV or WebM file into chat. Ask about a time range or compare a still image with the recording. Select **Live commentary** on the attachment to follow playback. **Continuous commentary (beta)** starts checked for each new video. It prepares two-second segments during playback and carries recent frame pairs and dialogue into the next answer. Seeking clears that history. Uncheck the option to analyze each segment independently.

[How continuous commentary works](docs/VIDEO.md#continuous-commentary) · [Compare both modes](docs/COMMENTARY.md#recorded-playback)

**412.9 tok/s** was the text generation speed shown for this response on an RTX 4090 D 48 GB. In this recording, the model identified a reading playlist and summarized the opening speech. The screenshot shows the original Chinese interface. The screenshot predates direct audio. The displayed speed measures text generation only.

![RUST-SPLASH video analysis of a reading playlist, showing 412.9 tok/s below the answer](media/rust-video-understanding.png)

[Set up FFmpeg and direct audio](docs/VIDEO.md#set-up-video-input) · [Send a video via the API](docs/VIDEO.md#send-a-video-with-powershell) · [Measure end-to-end latency](docs/VIDEO.md#timing-and-tests)

## Measured performance

These results were measured on an RTX 4090 D 48 GB. The table shows generation speed in tokens per second for six Qwen4-35B-A3B profiles. Each engine answered the same 80 prompts twice per profile. The change column compares mixed-task throughput with the corresponding Seppia run.

| Profile | Weight format | Seppia | RUST-SPLASH | Change | Rust general | Rust code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Q8_K_XL | 341.58 | **347.38** | +1.70% | 321.25 | 514.26 |
| 2 | Q8_K_XL | 346.09 | **351.18** | +1.47% | 322.84 | 526.06 |
| 6 | Q8_0 | 347.28 | **359.44** | +3.50% | 329.96 | 546.36 |
| 7 | Q8_0 | 348.50 | **354.93** | +1.84% | 326.60 | 527.15 |
| 8 | AD-IQ4_XS | 456.30 | **482.37** | +5.71% | 441.68 | 750.31 |
| 9 | Q8_0 | 345.62 | **360.21** | +4.22% | 330.49 | 549.41 |

On this system, mixed-task throughput improved by **1.47% to 5.71%**. Profile 8 reached **482.37 tok/s overall** and **750.31 tok/s on code tasks**. Code-only throughput was slightly lower than Seppia for profiles 1 and 7. Outputs differed on some prompts.

The [benchmark report](benchmarks/README.md) covers methodology, matching outputs, end-to-end throughput and a separate near-512K test. The results come from the original local Rust + CUDA build. Your checkpoint, prefill settings, prompt and available GPU memory will affect the result.

> **License notice** · Seppia and its derivatives are covered by the [Business Source License 1.1](vendor/seppia/LICENSE). Review the Additional Use Grant before production use. Splash components retain the [Apache License 2.0](LICENSE-Splash).

## Build and run

For Linux, follow the [native build instructions](docs/PLATFORMS.md#build-on-linux). For macOS, follow the [client setup](docs/PLATFORMS.md#connect-from-a-mac). The PowerShell steps below are for a Windows GPU host.

### 1. Build on Windows

Use a short checkout path and install the following prerequisites.

- One [compatible NVIDIA GPU](#gpu-support) with a Windows driver that supports CUDA 13.5
- Visual Studio 2022 with the x64 C++ tools and Windows SDK
- Rust for the MSVC target with Edition 2024 support
- PowerShell 7, CMake 3.28 or later, Ninja and Python 3.11 or later

```powershell
git clone https://github.com/linjian-ufo/RUST-SPLASH.git
Set-Location RUST-SPLASH
pwsh -NoProfile -File .\tools\build.ps1 -Jobs 6
.\dist\splash.exe gpu
```

The build downloads the required CUDA 13.5 Update 1 components to `.cuda/`, checks the archive hashes, runs Rust and GPU tests, and stages the runtime in `dist/`. The build also checks the CUDA code images in the DLL. Add `-Offline` once the SDK and Rust dependencies are cached. For a faster [single-architecture build](docs/GPU.md#choose-a-build), add `-CudaArch 86` for RTX 30, `-CudaArch 89` for RTX 40 or `-CudaArch 120` for RTX 50.

### 2. Configure your model

Supply your own GGUF weights. DFlash2 draft weights and the vision projector are optional. Edit `dist/models.json` after building. Keep only entries you intend to use and replace the example paths with your own. For a split model, point to the first shard and keep all shards in the same directory.

```json
[
  {
    "key": "8",
    "id": "qwen4-local-8",
    "label": "Qwen4-35B-A3B · AD-IQ4_XS",
    "model": "D:/Models/profile-8/model.gguf",
    "draft": "D:/Models/DFlash2",
    "vision": "D:/Models/profile-8/mmproj.gguf"
  }
]
```

The `key` field is a short model selector. The draft directory must contain `config.json` and either `model.safetensors` or a `model.safetensors.index.json` file with all referenced shards. The index takes precedence when both are present. Set `draft` or `vision` to `null` to omit that feature. Automatic prefill sizing uses memory estimates for the [six example profiles](config/models.example.json) when paths match. With custom paths, the engine uses backend defaults. To try the benchmark setting for profile 8, add `--prefill-chunk 8192` if there is sufficient free VRAM.

For video input, place FFmpeg and FFprobe in `dist/media-tools/` or on `PATH`. See the [video guide](docs/VIDEO.md) for setup and codecs. For sound, install the [direct audio adapter](docs/AUDIO.md#install-on-the-gpu-host). Rebuild the application and native library together when upgrading.

### 3. Create a local API key and start the engine

This example creates a random key under your Windows user profile only if the file does not exist. To use another single-line ASCII key file, pass its path to `serve --api-key-file`.

```powershell
$keyDir = Join-Path $env:APPDATA 'RUST-SPLASH'
$keyFile = Join-Path $keyDir 'api-key.txt'
[System.IO.Directory]::CreateDirectory($keyDir) | Out-Null
if (-not (Test-Path -LiteralPath $keyFile)) {
    $bytes = [byte[]]::new(32)
    [System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
    [System.IO.File]::WriteAllText($keyFile, [Convert]::ToBase64String($bytes))
}
.\dist\splash.exe doctor
.\dist\splash.exe serve --model 8 --host 127.0.0.1 --max-context 512K
```

The 512K launch above suits large-memory cards. [Start with less VRAM](docs/GPU.md#start-with-less-vram) for an 8K text-only example and settings for adding the draft and vision back.

The [local chat page](http://127.0.0.1:8080/) opens when the model is ready. Use it to attach images, audio or videos, change models and adjust reasoning effort and temperature. Press Ctrl+C in the server console to exit.

The engine keeps one model resident at a time. After 10 idle minutes it releases the weights and reloads them on the next request. The 512K window holds up to 524,288 tokens including the chat template, text, images, video tokens, acoustic features and generated output. Available memory depends on your model and other applications.

### 4. Test the API

Run this in a second PowerShell window. Requests accept the current model number or the ID reported by `/v1/models`.

```powershell
$base = 'http://127.0.0.1:8080'
$keyFile = Join-Path $env:APPDATA 'RUST-SPLASH/api-key.txt'
$auth = @{ Authorization = 'Bearer ' + [System.IO.File]::ReadAllText($keyFile).Trim() }
$id = (Invoke-RestMethod "$base/v1/models" -Headers $auth).data[0].id
$payload = @{
    model = $id
    messages = @(@{
        role = 'user'
        content = 'What is 17 plus 25? Reply with the number only.'
    })
    reasoning_effort = 'none'
    temperature = 0
    max_tokens = 64
} | ConvertTo-Json -Depth 8
$result = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -Headers $auth -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($payload))
$result.choices[0].message.content
$stats = Invoke-RestMethod "$base/v1/stats" -Headers $auth
$stats.splash.verify_budget
```

Inspect `$stats.splash.verify_budget` after generation to check the verification rounds and refits. The server also implements common fields for `/v1/responses`, `/v1/messages`, `/tokenize` and `/metrics`. See [HTTP handling](src/server.rs) and [request conversion](src/protocol.rs) for the supported behavior.

### Select a draft policy

After building the application and CUDA library together, add one of these options to the launch command on the GPU host. For a Mac client, set the option on its Windows or Linux server.

| Option | Behavior |
| --- | --- |
| `--drafter auto` (default) | Chooses Tree-DFlash2 for a compatible checkpoint and standard settings. Allows fallback when the tree is unavailable. |
| `--drafter tree-dflash2 --draft-tokens 7` | Requires the Seppia 5/8-row policy at load time. Use a draft with `block_size >= 8`, `selector_top_k >= 2`, mapped PLE, width at least 2 and default budget controls. |
| `--drafter splash` | Selects the original Splash controller. Use this for the DFlash2 and DFLASH3-NB benchmark baselines. |
| `--linear` or `--no-draft` | Uses linear verification or disables the draft entirely. |

Use `--draft-model <directory>` (alias `--drafter-path`) to override the selected draft. Tree-DFlash2 can reuse the same folder as DFlash2. For [DFLASH3-NB](#draft-model-downloads), point to its own compatible directory. See the [three configurations](benchmarks/q4-drafts.md#what-changed-between-configurations).

Inspect `GET /v1/stats` for `drafter.tree_policy`, `last_request.tree_rounds` and `last_request.tree_histogram`. Some constrained requests can bypass tree verification even with the policy loaded. The response reports the reason in `last_request.tree_fallback` when available.

## Credits

RUST-SPLASH builds on [Splash](https://github.com/incoai/splash) and [Seppia](https://github.com/sfumato-ai/seppia). Thank you to both teams. [NOTICE.md](NOTICE.md) lists source revisions, modifications, licenses and third-party notices. Supply your own models and credentials.
