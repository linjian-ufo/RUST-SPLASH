# RUST-SPLASH notices

RUST-SPLASH is a Windows and Linux x86-64 inference engine with a Rust service and a C++/CUDA backend. Each component retains its original copyright and license. Read the linked terms before using, modifying or redistributing the software.

## Seppia

**[Business Source License 1.1 and Additional Use Grant](vendor/seppia/LICENSE)** · [Third-party notices](vendor/seppia/THIRD_PARTY_NOTICES.txt) · [Upstream revision](https://github.com/sfumato-ai/seppia/tree/932d2f6de92dc2c5eeebd982a2b8afccfe14d6eb)

Seppia Copyright © 2026 ScrapeGraphAI Inc. (d/b/a Sfumato AI).

The modified copy in `vendor/seppia` changes Qwen4 model loading, prefill, DFlash2 tree verification, cost feedback and the build configuration. Changes include Q8_0 and Q5_1 PLE support, draft output reordering, a hot-token table, variable verification sizes and full-vocabulary verification. The video path adds timestamped prompt segments and two-frame temporal patch projection in the Qwen4 vision encoder. The audio path adds feature placement during Qwen4 prefill.

The single-request Tree-DFlash2 changes also draw on [Seppia v0.8.2 at ea36f3c](https://github.com/sfumato-ai/seppia/tree/ea36f3c35904ffc8603fcc630f0da66388678e55). The GPU selector and verification feedback adapt `src/models/common/dflash2/kernels/select.cu` and `src/models/qwen4/spec.cpp`. The Rust implementation in [src/budget/tree.rs](src/budget/tree.rs) adapts the 5/8-row selection policy from `src/models/common/spec/policy.cpp` and the Qwen4 path. The Seppia license and notices apply to these adaptations. The original Splash controller remains available separately.

The embedded library retains the sampling defaults and omits the standalone Seppia CLI and upstream test targets. The original Inkling2 token ID ranking is stored in the same order as integer constants in `shortlist.cpp`. The Seppia license applies to Seppia and its derivatives. See the Additional Use Grant for production terms.

## Splash

[Apache License 2.0](LICENSE-Splash) · [Third-party notices](NOTICE-Splash.txt) · [Upstream revision](https://github.com/incoai/splash/tree/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d)

The Rust port in `src/budget.rs` adapts VerifyBudget and the StepCosts estimator for online calibration and greedy verification. The scheduler in `src/scheduler.rs` adapts priority aging and idle release for one GPU. The browser client and icons in `assets/` come from Splash with changes for video preview and commentary, local model switching, sampling controls, GPU memory use and live verification statistics. The Splash notices include markdown-it, Highlight.js and their dependencies.

## Toolchain and model weights

The build uses Rust, MSVC or GCC, NVIDIA CUDA Toolkit 13.5 Update 1 and cuBLASLt. The Windows build scripts check components against the [NVIDIA redistribution manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.5.1.json). [Cargo.lock](Cargo.lock) records Rust dependency versions. The local build collects notices in `dist/licenses/`.

Model weights, draft models and vision projectors must be obtained separately under their respective licenses. NVIDIA, CUDA and other names and trademarks belong to their respective owners.

## Optional media tools

[FFmpeg and FFprobe](https://ffmpeg.org/) are installed separately. Check the license and enabled codecs of your build. See the [video guide](docs/VIDEO.md).

## Direct audio

The project includes acoustic processing code and an offline packer. The model files, converted adapter and ONNX Runtime binaries are separate downloads or local build outputs. The source licenses do not replace the terms of these components. See the [audio guide](docs/AUDIO.md) for the pinned inputs.

- [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) by FunAudioLLM and Alibaba Group uses the [FunASR Model Open Source License Agreement](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE). The packer uses the [mlx-community conversion](https://huggingface.co/mlx-community/SenseVoiceSmall), official normalization data and vocabulary to build an independent BF16 acoustic projection.
- The [Audio Spectrogram Transformer](https://github.com/YuanGongND/ast) by Yuan Gong and collaborators supplies [sound event features](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593). See its [BSD 3-Clause license](https://github.com/YuanGongND/ast/blob/master/LICENSE).
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) supplies the compatible tokenizer and embedding basis. Check the license for your particular weights, conversions and derivatives.
- Optional [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) speaker isolation uses the CPU version of [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2). The ONNX Runtime C API headers under `vendor/ort` retain the [MIT license](vendor/ort/LICENSE). The optional installer also copies the runtime notices and VoxLock license to the local speaker directory.

## UltraFast-Embodied design references

The DFLASH3-NB changes draw on [UltraFast-Embodied, revision 5822293](https://github.com/ultrafast-embodied/ultrafast-embodied/tree/582229304b28c576f6187780c3dbcff95a3f6b34) for GPU graph scheduling, selection by input layout and visual history handling. The implementation here was written for this project's Seppia backend. No upstream model weights, CUDA kernels, binaries or datasets were imported. Original VLA and RUA code in the reference project carries Apache-2.0 terms. RUAInfer is credited to The RUAInfer Authors, copyright 2026. See the [upstream notice](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/NOTICE) for contributors and third-party terms.
