# RUST-SPLASH · 从 UltraFast-Embodied 研究到七项移植判断

[English](ULTRAFAST.md) · [实测与核验](../benchmarks/ultrafast.md) · [项目首页](../README.md)

这次在原有 Qwen4、GGUF 和 Seppia 推理路径上适配了六项设计。第七项需要独立的机器人动作模型。设计参考 [UltraFast-Embodied 的固定版本](https://github.com/ultrafast-embodied/ultrafast-embodied/tree/582229304b28c576f6187780c3dbcff95a3f6b34)。其 GR00T 单卡执行图和 Lento 八卡张量并行使用不同的模型、精度和硬件，不能直接套用其性能数字。

## 先确认当前使用的草稿

在 Windows 或 Linux 的 NVIDIA 主机上，把 CUDA 版 DFLASH3-NB 的 `config.json`、`DFLASH3-NB.safetensors`、`model.safetensors.index.json` 放在同一独立目录。索引应把全部张量指向这份权重。使用原主模型和匹配的视觉投影，按[构建说明](../README.md#build-and-run)重新编译服务及 CUDA 库。macOS 可从网页或 API 连接，优化运行在主机上。

下面用 `--drafter splash` 选择原有在线校准。保留自动策略时，兼容的 NB 权重也可使用 5/8 行树。若要在多个主模型间切换时沿用 NB，在每个配置条目中分别设置 `draft` 目录。

```powershell
.\dist\splash.exe serve --model 8 --draft-model ./DFLASH3-NB --drafter splash --host 127.0.0.1
```

```bash
./dist/splash serve --model 8 --draft-model ./DFLASH3-NB --drafter splash --host 127.0.0.1
```

用已认证的 `GET /v1/stats` 检查 `drafter.checkpoint`。底层的 `drafter.kind` 可以是 `dflash2`。检查点名称、树策略和主模型的量化方式是三件事。不要用吞吐量猜测加载的权重。

## 1. 自研 CUDA 算子

[VLA 的图处理代码](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/VLA/GR00T-N1.7/RTX-4090/src/native/graph.cu)把部分固定大小的内存操作改成可调度的 GPU 节点。这里的重复开销主要来自每轮独立提交的小传输。[stage_tree_inputs_kernel](../vendor/seppia/src/models/qwen4/kernels.cu) 使用一个 32 线程的线程束，将当前位置、旋转位置和 PLE 前文 token 从映射的主机缓冲区写入原设备缓冲区。输入值每轮更新，图内地址保持稳定。

## 2. DFLASH3-NB 推测解码

[RUA 草稿实现](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/RUA/Lento-1.0/runtime/RUAInfer/ruainfer/models/ultrafast/draft.py)先更新已验证特征，再生成下一批候选。[DFlash2::advance](../vendor/seppia/src/models/common/dflash2.cpp) 直接读取上轮验证得到的特征，按同一 CUDA 流的顺序执行提交和下一轮草稿。草稿阶段少一次设备内复制和一次图提交。轮次参数、采样种子及动态候选词表仍在重放前更新，不写死到图里。

## 3. Prefill 预填充

[RUA 的预填充策略](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/RUA/Lento-1.0/8x-A800-80GB/kernels/prefill/README.md)根据输入布局选择执行图。本项目仅对从位置 0 开始、能一次处理完的 16～1,024 token 纯文本尝试复用。要求已开启 CUDA Graph、映射 PLE、记录草稿特征，且嵌入层在设备上。当专家权重卸载到主机时，跳过这项短文图优化，避免复用动态变动的专家布局。

[前向实现](../vendor/seppia/src/models/qwen4/forward.cpp)在第三次遇到相同长度时尝试捕获层计算，每个模型最多保留两种长度。每次都写入当前输入，图中没有缓存上次回答。续写、长文、图像和音频走原有处理流程。512K 是可配置的上下文上限，不能据此推断长文加速。

## 4. 算子融合与验证结果回传

[RUA 的融合算子](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/RUA/Lento-1.0/8x-A800-80GB/kernels/decode/source/fused.cuh)通过减少中间读写降低开销。本项目把位置与 PLE 搬运合成一个核，并将贪心选词、验收和结果写回放入同一次图提交。[验证代码](../vendor/seppia/src/models/qwen4/spec.cpp)只在无约束、无有效惩罚的贪心树验证中使用映射结果。CPU 等待流同步后再读取接受数和实际输出。非零温度、约束和惩罚保留原验证逻辑。

保留通用 CUDA 后端的完整 logits 与已有候选筛选逻辑。未引入 SEP 专用的 SM89 机器码。两套树策略继续各自记录行数与接受结果。

## 5. CUDA Graph

[RUA 的执行图管理](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/RUA/Lento-1.0/runtime/RUAInfer/ruainfer/models/ultrafast/graphs.py)把指针稳定性和布局作为复用条件。[草稿联合图](../vendor/seppia/src/models/common/dflash2.h)以提交行数、候选词表档位和验证特征地址为键，最多 24 项。[验证图](../vendor/seppia/src/models/qwen4/internal.h)把映射与非映射路径分开。捕获不支持时，草稿退回原来两次提交，短文预填充退回逐层计算。重建模型、改变上下文或相关权重布局时清理对应的短文图。

## 6. 图像帧复用

[RUA 的滚动缓存](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/RUA/Lento-1.0/runtime/engine/rolling.py)指出不同图像可能有相同的占位符。这里由[视觉编码器](../vendor/seppia/src/models/qwen4/vision.cpp)核对完整 RGB 内容、宽高和单图或双帧标记，双帧必须顺序一致。只在完全相同的条件下复用视觉投影。改变问题仍需执行文本推理，交换帧顺序会重新编码。

缓存保存在当前视觉实例的主机内存中，最多四项，像素和投影有效数据合计最多 32 MiB。超大输入直接编码。首次编码增加保存开销，适用于重复画面。缓存跨请求保留至淘汰或卸载模型，不写入磁盘。对不希望保留图像的服务，可用掩码 7 关闭这一项。

## 7. 机器人动作生成的适用边界

[GR00T 的动作接口](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/VLA/GR00T-N1.7/RTX-4090/src/BLOCK_INTERFACES.md)需要主相机和腕部相机、机械臂状态、噪声与四步去噪，输出七路动作序列。六个 Qwen4 聊天配置没有这些动作头、权重和设备接口。本项目没有接入运动控制，也没有用工具调用模拟动作生成。

## 开关与复验

四个执行开关覆盖上述六项优化。启动时读取十进制环境变量 `SEP_SPLASH_ULTRA`，可将需要的数值相加。默认 15 表示允许全部路径，0 表示关闭全部新增路径。掩码只表示允许，实际执行看计数增量。

| 数值 | 执行路径 | `splash.ultrafast` 中的证据 |
|---:|---|---|
| 1 | 草稿提交与提案联合图 | joint_hits、joint_captures、joint_fallbacks |
| 2 | 贪心验证的映射输入输出 | mapped_rounds |
| 4 | 重复短文本形状 | prefill_hits、prefill_captures、prefill_fallbacks |
| 8 | 完全相同的图像或有序帧对 | image_hits、image_misses、image_bytes |

在新启动的空闲视觉配置上执行 `python tests/ultrafast.py`，脚本会在本机发送合成文本和图片请求，检查答案与计数变化。自定义密钥文件可通过 `--key-file` 传入路径。关闭优化的对照组可执行 `python tests/ultrafast.py --mask 0`。完整步骤见[英文说明](ULTRAFAST.md#reproduce-the-check)。
