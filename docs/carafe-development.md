# 独立 CARAFE 开发记录

目标是让 FreqFusion 和独立 CARAFE 都能通过 pip 安装。CARAFE 的参数、边界、通道分组和一阶梯度以 MMCV 为基准。性能目标是让代表性 FreqFusion 输入上的 CUDA 耗时低于 MMCV 的一半，分别报告前向和前向加反向。

## 使用与实测

已有适合本机的 PyTorch 时，在仓库根目录运行 `python -m pip install .`。Linux 上使用计算能力 8.0 及以上的 NVIDIA GPU 时，推荐 `python -m pip install '.[cuda]'`。独立安装不需要 MMCV，旧实验目录仍需按各自的说明安装框架。

```python
import torch
from freqfusion import CARAFE, FreqFusion, carafe

x = torch.randn(1, 64, 16, 16)
weights = torch.randn(1, 25, 32, 32).softmax(dim=1)
y = carafe(x, weights, kernel_size=5, group_size=1, scale_factor=2)
assert y.shape == (1, 64, 32, 32)
```

在一张 NVIDIA H20 上，用同一进程的同一批输入对比 MMCV 2.1.0。对每种形状分别测试 FP32、FP16 和前向、前向加反向。每一项先用 `atol=rtol=0` 检查输出以及训练时的两项梯度，随后预热 20 次，再交替测量 5 轮，每轮 100 次，取每种实现每次调用耗时的中位数。加速比为 MMCV 耗时除以独立算子耗时。

| 测量 | 前向 12 项 | 前向加反向 12 项 |
| --- | ---: | ---: |
| [常规调用，首次零容差测试](carafe-h20-comparison.csv) | 2.817–5.965 倍 | 2.349–10.320 倍 |
| [加入双精度后的复测](carafe-h20-retest.csv) | 2.804–5.109 倍 | 2.164–10.331 倍 |
| [该轮安装包](carafe-h20-wheel.csv) | 2.807–5.644 倍 | 2.290–10.228 倍 |
| [CUDA Graph 回放，单独测量](carafe-h20-graph.csv) | 2.564–3.692 倍 | 3.575–10.268 倍 |

表中为 CARAFE 的热启动耗时比，未计入首次编译。整网耗时还包括卷积、掩码生成和重采样。测试只覆盖表中硬件和输入，其他设备、尺寸及普通 PyTorch 路径的倍率需要另测。

加速路径要求 PyTorch 的 CUDA 版本、Triton 3 或以上，以及适用的 GPU。支持 FP16、FP32、FP64，核尺寸 1、3、5、7，倍率 1、2、3。连续且地址对齐的输入可使用 C++ 调用层，需要 Ninja 和宿主 C++ 编译器。其他布局直接由 Python 调用 Triton。不具备上述加速条件时，纯 PyTorch 路径仍可训练。需要复验时，在有匹配版 MMCV CUDA 扩展的测试环境中运行以下命令。

```bash
python -m pytest tests/test_carafe.py -q
FREQFUSION_DISABLE_NATIVE=1 python -m pytest tests/test_carafe.py -q
python -m benchmarks.benchmark_carafe --require-native --min-speedup 2
python -m benchmarks.benchmark_carafe --timing graph --require-native --min-speedup 2
```

训练自 MMCV 版本的 FreqFusion 可以沿用原参数名和缓冲量，用 `strict=True` 加载。已核对旧代码合成权重、模型输出和梯度，未重跑论文数据集。2024 年反射填充版在图像边缘的行为与 MMCV 有差异，该版本请指定 `carafe_mode="legacy"`。更新后的兼容性检查见[发布验收](release-verification.md)。

## 已确认

- 原单文件在找不到 MMCV 时使用镜像边界，且备用路径没有实现通道分组。MMCV 对每个输出坐标以整除确定输入中心，按通道组选择权重，并跳过图像外的邻居。
- FreqFusion 默认使用 3×3、倍率 1 和 5×5、倍率 2。两次掩码传播的输入分别是 25 和 9 通道，因此测速需要覆盖窄张量。
- MMCV CUDA 路径在计算前后转置张量。先测量能直接读取 PyTorch 张量布局的一组融合内核，再按实际结果优化。
- Python 包保留 `from FreqFusion import FreqFusion` 和旧模块路径，同时提供 `from freqfusion import FreqFusion, CARAFE, carafe`。仅在支持的 CUDA 输入上加载 Triton。已有框架的复现目录各有自身的安装流程，本次改动位于独立包入口。
- 在隔离的 Linux 容器完成离线校验。使用同一套 wheel、合成记录与对照脚本进行 H20 验证，按 SHA-256 校验文件。
- H20 测试使用 Python 3.10、PyTorch 2.1.0+cu121 和 MMCV 2.1.0 CUDA 扩展。在临时目录中单独引用同机的 Triton 3.6.0 和 pytest 8.4.1。隐藏 GPU 运行时，安装包已通过 15 项 CPU 测试。启动单卡测试前重新采样显存和计算占用。
- 用改动前的 FreqFusion 类生成状态字典，新类可以严格加载。给两个模型接入同一个算子时，三路输出逐元素相等。旧类的掩码整理在分组大于 1 时会因张量步长触发 `view` 错误，现已用 `reshape` 修复。
- 继续核对时发现纯 PyTorch 的自动求导会改变 FP16 累加顺序。已用两个抵消样例复现，特征梯度自动求导为 `2`，按 MMCV 顺序为 `1`，掩码梯度自动求导为 `2`，按 MMCV 顺序为 `0`。修复目标是让有无 Triton 的 FP16 路径遵循同样的两种梯度规约顺序。
- 已修复两种 FP16 梯度的累加顺序并用 7 组非连续张量对照逐元素参考计算，覆盖窄通道、每组多于 32 通道、5×5 和 7×7 窗口以及倍率 3。真机测试现在对 PyTorch 和 Triton 两条路径都与 MMCV 做前后向对照。
- 原始对照环境的 PyTorch 2.1.0 绑定 Triton 2.1。该版本没有 CUDA 掩码梯度所需的 `tl.split`，自动选择现在会检测 Triton 版本，低于 3 时使用 PyTorch。
- 在干净的 Python 3.12 容器中，Triton 3.0 的导入会用到其 wheel 元数据中遗漏的 `setuptools`。CUDA 安装选项已补上该运行依赖，自动选择也会在 Triton 导入失败时使用 PyTorch。
- Triton 3.0 编译器不支持对作为一个常量传入的步长元组索引。三个 CUDA 内核改为逐维传入步长，继续支持非连续输入。
- MMCV 的 FP64 CUDA 路径用 FP32 共享内存暂存掩码，并单独用 FP64 计算掩码梯度。PyTorch 的 CUDA 路径复现了这两种精度规则，CPU 的 FP64 路径继续使用完整的双精度运算，便于做数值梯度检查。

参考实现见 [MMCV 2.2.0 Python 接口](https://github.com/open-mmlab/mmcv/blob/v2.2.0/mmcv/ops/carafe.py) 和 [CUDA 源码](https://github.com/open-mmlab/mmcv/blob/v2.2.0/mmcv/ops/csrc/common/cuda/carafe_cuda_kernel.cuh)。

## 验收进度

- [x] 实现可微分的 PyTorch 路径与可选 CUDA 加速路径。
- [x] 在 CPU 上核对边界、分组、不同倍率、非连续输入和梯度。另验证了 FreqFusion 的 BF16 自动混合精度和梯度检查点。
- [x] 用 Triton 3.6.0 解释器验证 5 种输入形状和两种精度，覆盖分组、非连续布局、倍率 1/2、通道数 9/25 和每组超过 32 个通道的情况。FP16 前向和两项梯度与按源码编写的参考计算逐元素相等。
- [x] 初版在 Triton 3.0.0 和 3.6.0 上均通过 SM86 和 SM90 离线编译。每个版本覆盖 6 组形状、FP32/FP16、前向和两项梯度，各生成 72 个 CUDA 二进制内核。
- [x] 在支持 CUDA 的环境与 MMCV 直接比较输出、两个输入的梯度和 FreqFusion 权重加载。
- [x] 记录预热并同步后的 CUDA 测速，覆盖 FP32、FP16、推理和训练。
- [x] 构建 `dist/freqfusion-0.1.0-py3-none-any.whl`，在无 MMCV 的隔离 macOS 和 Linux 环境安装并复验 FP16 两项梯度和模型前后向，更新 README。
- [x] 保存 H20 上原版 MMCV 的耗时和合成数值记录，将真实参考数据纳入 CPU 回归测试。本机安装 wheel 后 16 项通过，35 项需要 CUDA。H20 的 51 项全部通过。

CUDA 对照和测速入口见 [安装及验证说明](../README.md#standalone-carafe)。基准脚本先比较结果，再交替测量两种实现，最后用耗时中位数计算加速比。`--min-speedup 2` 会检查每个启用的组合。

## H20 基准采集

在已有的 MMCV 环境单独运行公开算子，输入为临时生成的合成张量。采集真实 MMCV 的输出、两种梯度以及前向和前向加反向的耗时。下面为调优前的记录，最终加速比使用上方同卡交替测量的数据。

- 实测环境为 NVIDIA H20、PyTorch 2.1.0+cu121、CUDA 12.1 和 MMCV 2.1.0。每项预热 20 次，使用 CUDA 事件测量 5 轮，每轮 100 次，记录各轮平均耗时的中位数。6 种输入形状 × 2 种精度 × 2 种模式共得到 24 条记录，详见 [原版 MMCV 耗时及其一半的目标耗时](carafe-h20-mmcv-baseline.csv)。
- 使用 H20 上 MMCV 2.1.0 导出的合成参考数据核对 13 组输入。纯 PyTorch 路径通过全部 13 组，Triton 3.6.0 解释器通过适用的 12 组。两条路径的 7 组 FP16 输入均在前向和两项梯度上逐元素相等。FP32 前向最大绝对差为 `1.19e-7`，特征梯度为 `2.39e-7`，掩码梯度为 `3.82e-6`。纯 PyTorch 的 FP64 对照使用与 CUDA 路径相同的掩码转换，最大差为 `2.78e-17`。
- H20 上的旧版 FreqFusion 使用固定的公开提交 `3fb0c706`，测试启用了偏移重采样。本地严格载入它的 23 项合成参数和缓冲量。相同权重和输入在 H20 默认卷积设置与关闭 TF32 时，重采样输出的差达 `3.60e-4`。关闭 TF32 后，独立版 CPU 的三路输出与原版 H20 的最大绝对差为 `4.77e-7`，两个输入梯度的最大差为 `3.73e-9`。
- 已将算子和旧模型的合成参考张量保存在 [`tests/fixtures`](../tests/fixtures)。运行 `python -m pytest tests/test_carafe.py -k recorded` 即可在 CPU 上复查 H20 记录。模型参考权重用固定随机种子初始化，基准侧 TF32 已关闭。

## 同卡对照与调优

- 使用计算持续空闲的 H20 测量。连续 60 秒的 31 次采样均显示计算占用和显存带宽占用为 0%。单次测试限制 PyTorch 分配器使用不超过单卡显存的 2.5%，监测原有进程活动。首轮测试峰值保留 22 MiB，首轮测速为 230 MiB。
- 用实际安装的 wheel 执行测试，37 项全部通过。覆盖两条后端的前向、特征梯度和掩码梯度，包含 FP16 逐元素检查，以及开启重采样时 FreqFusion 接入原版算子前后的输出对比。
- 首轮常规 PyTorch 调用中，24 项只有 7 项达到 2 倍。小张量前向耗时约 34–38 微秒，训练约 293–304 微秒。对独立内核计时发现，256 通道上采样时 FP32 掩码梯度耗时约 502 微秒。先分别排查小张量的启动开销和大张量的内存访问，再用相同测试条件复测。
- 逐项测量后，掩码梯度改用像素在前、通道在后的分块，并在连续张量上直接按像素编号读取梯度。相邻线程现在可以合并读取相邻像素，256 通道 FP32 上采样的掩码梯度耗时从约 502 微秒降至 102 微秒。前向每块处理 1 通道 × 128 像素，特征梯度为 2 × 64，掩码梯度为 64 像素 × 至多 32 通道。
- 单独缓存 Python 侧的 Triton 调用后，9 通道的小张量训练仍需约 113 微秒。用可选的 C++ 调用代码将前后向直接接入 PyTorch 自动求导，原型在同一输入降到约 73 微秒。原型对照的四组 FP32 前向和两项梯度均逐元素相等。调用代码复用 Triton 生成的内核，使用 PyTorch 当前 CUDA 流。安装阶段不编译，缺少构建环境时继续走普通的 Triton 或 PyTorch 实现。
- 首次集成后的 wheel 在原有 37 项测试上全部通过，24 项同卡测速的推理加速为 2.81–5.72 倍，前向加反向为 2.62–10.34 倍。接着收紧 FP32 对照至零容差，并用默认 `carafe` 入口测速。新增对非连续输入、有偏移的切片、扩展的梯度、单个输入梯度、自定义 CUDA 流及模型参数梯度的检查。
- 纯 PyTorch 的 FP32 反向现在也遵循 MMCV 的累加顺序，CPU 和 CUDA 的 FP32 乘加使用更高的中间精度，在每步写回时舍入。PyTorch 2.1 的 CPU 实现对混合类型的原位乘加触发内部断言，改为对三个输入显式转换后再运算。该处理不经过 CUDA 加速内核。

## 加入旧 checkpoint 自动识别前的安装包验收

- 本机生成的 `freqfusion-0.1.0-py3-none-any.whl` 共 25,273 字节，SHA-256 为 `b886a3a04e32b5cad848bf3eef31b046a438a9b835b79abfac059b8851a6a3d3`。已逐项核对安装包内的源码和校验记录。默认依赖只有 PyTorch 与 NumPy。CUDA 可选项包括 Triton、Ninja 和 setuptools。
- H20 上使用 MMCV 2.1.0、PyTorch 2.1.0+cu121 和 Triton 3.6.0，分别开启和关闭 C++ 调用层，各有 51 项通过。验证了 7×7 核和 3 倍上采样。Triton 的 FP16、FP32、FP64 算子用零容差核对。纯 PyTorch 的 FP16、FP32 也用零容差，FP64 对照采用相对误差 `1e-12`、绝对误差 `1e-13`。模型的三路输出用零容差，输入和参数梯度允许 `grid_sample` 的并行累加误差。
- 在完全没有 MMCV 的 H20 环境分别复查 PyTorch 2.4.0+cu124 搭配 Triton 3.0.0、PyTorch 2.10.0+cu128 搭配 Triton 3.6.0。两边的 6 项合成记录和导入测试均通过，启用重采样的 GPU 模型前后向和 C++ 调用层也已核验。对照环境的旧 PyTorch 和独立引用的 Triton 只用于容纳既有 MMCV 扩展，普通用户可直接使用这两组配套版本。
- 在无 MMCV 的 macOS 上从临时目录导入已安装的 wheel，运行 README 的 5 个代码示例，检查 BF16 自动混合精度以及开启和关闭梯度检查点的训练。示例中的骨干网络由形状匹配的随机输入代替。
- 该轮 wheel 的常规调用中，24 项全部超过 2 倍，加速比中位数为 3.77 倍。4 份 CSV 与原始测速日志逐份核对 SHA-256 后，已释放 GPU 并清理远程测试目录。
