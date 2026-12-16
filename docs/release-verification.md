# FreqFusion 独立版发布验收

## 执行顺序

1. 核对仓库根目录、SegNeXt、Mask2Former 以及 MMDetection 的原版实现和配置，利用未修改的原版代码保存、加载并比较权重。寻找论文公开的真实训练权重补充验证。
2. 独立包的默认安装只依赖 PyTorch 和 NumPy。补充本机编译、检测和可明确选择的后端，核对缺少 GPU、编译器和可选依赖时的行为。
3. 分别验证源码包和 wheel，回归安装、推理、训练、旧模型权重以及 CUDA 提速。记录实际测过的机器和版本。
4. 兼容性验收通过后推送 GitHub，再发布 PyPI。独立环境中从公开源执行 `pip install freqfusion` 并验证导入。

## 初查

- 基线提交 `3fb0c706` 的代码在已安装 MMCV 时使用零边界，否则使用反射边界。权重里没有用于区分边界处理的标记，两条路径需要分别验证。
- SegNeXt 的重采样器以 8 通道相似度作为偏移输入。根目录、Mask2Former 和 MMDetection 默认还拼接了压缩特征。原始参数形状不同，后续通过严格加载检查，禁止静默丢弃不匹配参数。
- 已快进包含 Apache-2.0 许可文件的上游提交 `a789c17`。GitHub 仓库可写。首次检查时 PyPI 尚无公开的同名项目。此前测试使用合成权重，需明确区分论文训练权重和原版代码生成的回归样例。

## 兼容性实现与验证进度

- 默认采用原版 MMCV 的零边界计算，训练时使用 2024 年反射边界的模型显式传入 `carafe_mode="legacy"`。用 `checkpoint_prefixes` 检查完整模型中的层，`FreqFusion.from_checkpoint` 可提取一层并严格加载。SegNeXt 两种重采样器输入形状可通过权重区分。参数无法体现的非默认配置仍需使用原训练设置。
- Mac 的 MPS 直接执行逐项乘加时，和 NVIDIA H20 的 MMCV 记录相比，FP32 误差最大约 4.77×10⁻⁷。改用 Metal 融合乘加的实验中，5 组 FP32 和 7 组 FP16 的输出与两项梯度均逐值一致。老版本无法编译 Metal 时让 FP32 CARAFE 在 CPU 上运算后返回原设备。
- 增加 `python -m freqfusion.compile` 供本机预编译和校验，增加 CUDA 自动模式下的编译失败回退。显式选择 Triton 时保留原始错误。下一步用原版代码生成权重、以真实设备和独立安装包重测。

## 安装与原版回归

- 使用源码包构建通用 wheel，两个发布文件均通过 `twine check --strict`。在项目目录外分别安装测试，macOS ARM64、Python 3.12、PyTorch 2.14.1 的 CPU 和 Apple GPU 各安装方式均通过 23 项，跳过 35 项 CUDA 专用测试。Metal 本地编译校验通过。
- Linux x86-64、Python 3.10、PyTorch 2.1.0 禁用 GPU 后，通过 22 项，跳过 36 项。固定读取 `a789c17` 的原版实现，在 macOS CPU、MPS 和 Linux CPU 各执行一步训练后保存。反射填充版的 23 个参数或缓冲量严格加载，3 种输入尺寸 × 3 路输出全部零误差。
- 已找到 Faster R-CNN R50 和 Mask R-CNN R50 两个训练任务的原始 checkpoint。检测模型含四组 `neck.alignment` 权重，原 FPN 从低到高调用其中三组。检查计划覆盖四组单层和三次串联融合。权重及设备地址不包含在发布文件内。

## 原版训练 checkpoint 结果

在 RTX 3090、Python 3.9、PyTorch 1.11.0+cu113、MMCV 1.5.0 上，将仓库提交 `a789c17` 中原封不动的 MMDetection FreqFusion 类与安装包的 PyTorch 实现比较。每次向两者提供同一组 FP32 输入。旧 PyTorch 不支持 `weights_only=True`，因此验证时在本地以仅允许张量存储和有序字典的读取器打开训练文件，将原始字典传入新版接口。没有转换或微调权重。

| 原始实验 | 逐层严格加载 | 三路输出逐值相同 | 按原版顺序串联融合 |
| --- | --- | --- | --- |
| Faster R-CNN R50 | 4 × 23 项 | 36 / 36 | 通过 |
| Mask R-CNN R50 | 4 × 23 项 | 36 / 36 | 通过 |
| Panoptic FPN R50 | 4 × 19 项 | 36 / 36 | 通过 |
| Panoptic FPN R101 无重采样归一化实验 | 4 × 19 项 | 36 / 36 | 通过 |

- 每个 checkpoint 有四个 `neck.alignment` 层。逐层输入分辨率分别取 5×7、8×10、16×16 及对应的两倍尺寸。用 `torch.testing.assert_close(rtol=0, atol=0)` 检查低通掩码、高分辨率输出、上采样输出。合计 336 项参数或缓冲量，144 个输出张量全部匹配。串联验证使用 4 级侧向特征和 3 次融合，逐级检查。
- 两份 Panoptic FPN 本地训练文件均未使用重采样归一化。直接用带归一化的旧类加载时会少四项参数，按训练权重设为 `feature_resample_norm=False` 即可严格加载。新版从已有参数识别这个差别。公开的 R101 配置开启了该选项，不能据此把本次 R101 文件当作同一份公开权重。
- 同机额外运行根目录的两种边界实现、SegNeXt、MMDetection 和 Mask2Former 原始代码，训练一步后保存，均可由新版严格加载并得到相同的三路输出。这部分是程序生成的回归样例。
- 结论限于上述设备、配置和融合模块。未重跑全量数据集，未验证不同版本的骨干网络、任务头或训练过程中每一步的浮点累加能跨设备逐位复现。

完整克隆仓库并安装本项目后，在带有 MMCV CUDA 扩展的环境运行下列命令可复验。对已有 checkpoint 的命令使用支持 `weights_only=True` 的 PyTorch。

```bash
python tests/compare_original.py --variant all
python tests/compare_original.py --variant mmdet --checkpoint faster_rcnn.pth
python tests/compare_original.py --variant panoptic --checkpoint panoptic_no_norm.pth
```

只测试原单文件的无 MMCV 反射边界时，可在 CPU 上运行 `python tests/compare_original.py --variant legacy --device cpu`。

## 可选编译与发布文件

- 在同一 RTX 3090 的独立临时目录中，增加 Triton 3.0.0 后强制选择加速路径，并禁用 C++ 调用层。用 `python -m freqfusion.compile --device cuda` 编译并检查前后向，再对这四份真实训练文件执行相同对照，144 个输出和四次串联融合均通过。测试使用临时的驱动库链接目录解决旧系统缺少 `libcuda.so` 开发链接的问题。正常用户可使用与驱动相配的开发环境。
- 为兼容旧版 Python 的源码构建和当前许可证元数据标准，用 Hatchling 生成包含 Apache-2.0 许可证的源码包与通用 wheel。两种安装文件均通过 Twine 严格检查，wheel 中 9 份运行源码与上述实测版本逐字节相同。在源码树外重新安装两种文件，macOS 仍各通过 23 个测试，旧单文件对照和 Metal 编译检查通过。
- 发布工作流构建一次，分别在 Linux、macOS 和 Windows 的 Python 3.10、3.12 上安装 wheel 与源码包。只有手工从主分支发起发布并通过全部测试时才向 PyPI 申请短期凭证。普通推送只执行构建和测试。

## 本机编译说明

- 在受支持的 Linux NVIDIA 环境，安装 `python -m pip install "freqfusion[cuda]"`，再执行 `python -m freqfusion.compile --device cuda --shape 1 64 32 48 --dtype float32 --kernel-size 5 --group-size 1 --scale-factor 2 --require-native`。该命令在当前设备编译，检查前向、特征梯度和掩码梯度。其他形状会在实际使用时按需编译。默认安装无需用户手工编译。
- Triton 需要可用的宿主编译器和驱动开发库。若提示缺少 `-lcuda`，请让编译器的 `LIBRARY_PATH` 包含匹配当前驱动的 `libcuda.so`。若在旧 PyTorch 的 C++ 编译中缺失 `nv/target`，请将相配的 NVIDIA CCCL 头文件根目录加入 `CPLUS_INCLUDE_PATH`。在本次的旧系统上，用临时目录提供驱动链接和 CCCL 12.4 头文件后，PyTorch 1.11 与 Triton 3.0.0 也可构建 C++ 调用层。代码使用旧版 C++ API 已支持的张量梯度标记。
- 仅在出现编译依赖问题时自动放弃相应的加速路径。可通过 `FREQFUSION_DISABLE_NATIVE=1` 停用 C++ 调用层，通过 `FREQFUSION_BACKEND=torch` 停用 Triton。用 `backend="triton"` 或命令行预编译可明确看到编译错误。
- macOS 能够编译 Metal 时可选 `python -m freqfusion.compile --device mps`。CPU、Windows 或当前设备缺少对应编译工具时直接使用基础包。PyTorch 必须支持所用操作、设备、精度和 Python 版本。

## 首次推送的安装包回归

首次推送的通用 wheel 的 SHA-256 为 `6deb4c7643fca3698791cb802b0735685eea918479f1037dd60abf72b98c8882`。它使用兼容 PyTorch 1.11 的 C++ 梯度检查。在 RTX 3090 上强制使用已编译的 C++ 调用层后，四个真实 checkpoint 的 144 个张量和四次串联融合仍与原始 MMCV 逐值相同。只对特征、只对掩码、同时对两者求梯度三种设置均通过零容差检查。macOS 上重装该 wheel 和源码包，各通过 23 项测试。

## GitHub 验收

[首轮 GitHub Actions](https://github.com/Linwei-Chen/FreqFusion/actions/runs/49717449677) 成功。Ubuntu、macOS、Windows 在 Python 3.10 和 3.12 的六个组合中分别安装并测试 wheel 和源码包。下载工作流产物后再次核对，两份文件的 SHA-256 与本地完全相同。用该 wheel 从独立目录安装并读取独立模块的完整状态字典，三路输出相同。工作流在普通推送时跳过 PyPI 发布。

本次 H20 连续多次观测均未遇到持续一分钟的空闲窗口，未在有其他计算任务时重测。H20 的既有数据来自[此前实测](carafe-development.md)，本轮另用 RTX 3090 对比当前 wheel 和 MMCV 1.5.0。首轮 24 项均先通过输出及梯度检查，17 项达到两倍。后续测试重点是较大的输入。

## RTX 3090 性能排查

[首轮记录](carafe-rtx3090-initial.csv)中，较大特征图的重复读取较多。单测每个计算步骤时，256 通道、输入 50×84、FP32、5×5 两倍上采样的前向内核约 243 微秒。让同一个输入位置的四个子像素共用邻域，按 2 个通道、128 个像素分块，约 109 微秒。大张量的掩码反向按同一位置调度相邻权重，以提高输出梯度复用率。只为计算能力 8.6 的 FP16、FP32 大特征图选择这组分块，并单独核对有尾部像素的张量。其他设备使用原分块。


[优化后完整测速](carafe-rtx3090.csv)使用 RTX 3090、PyTorch 1.11.0+cu113、Triton 3.0.0、MMCV 1.5.0，在默认入口启用 C++ 调用层。每项先零容差核对输出，训练时还核对两项梯度。预热 20 次，交替运行 5 轮，每轮 100 次取中位耗时。24 项均超过 2 倍，前向 2.553–4.547 倍，前向加反向 2.115–6.038 倍。首次编译时间和其余网络结构不在计时范围内。

优化后重新构建的 `freqfusion-0.1.0-py3-none-any.whl` 的 SHA-256 为 `ab51334251259a105a0a47289f9139fca9eab3b7db343964a4f52ef75d70cbaf`。RTX 3090 使用此 wheel，额外加入 32×35 的低分辨率输入触发新分块。四份真实 checkpoint、16 个模块、4 种尺寸、每种 3 路输出，合计 192 个张量在零容差下通过，4 次串联融合也一致。额外用 130 通道、2 组、33×35 和 128 通道、64×65 两种形状分别检查 FP16、FP32 的前向与两项梯度，均逐值相同。用 Mac 单独安装此 wheel 和源码包，分别通过 23 项测试。

## PyPI 0.1.0 正式发布

2026 年 12 月 16 日，[正式发布流程](https://github.com/Linwei-Chen/FreqFusion/actions/runs/49727389405)从提交 [8c09f2c](https://github.com/Linwei-Chen/FreqFusion/commit/8c09f2c894fb815219df309a2e6df44eb4684d3e) 构建并发布了 [freqfusion 0.1.0](https://pypi.org/project/freqfusion/0.1.0/)。Ubuntu、macOS 和 Windows 各自使用 Python 3.10 和 3.12，六组测试都通过了 wheel 和源码包验证。

PyPI 公布的两个文件与本地和正式发布流程中测试的文件具有相同的 SHA-256。

| 文件 | SHA-256 |
| --- | --- |
| `freqfusion-0.1.0-py3-none-any.whl` | `ab51334251259a105a0a47289f9139fca9eab3b7db343964a4f52ef75d70cbaf` |
| `freqfusion-0.1.0.tar.gz` | `645aedeb448ffd913d92930748d2e3a22c006456ee7f56d74de2acc977cb3ad2` |

在独立环境中从公共 PyPI 执行 `pip install --no-deps --no-binary=freqfusion freqfusion`，单独验证源码包的下载、构建和安装。构建后的 9 份 Python 和 C++ 源码与正式 wheel 逐字节相同。

### 在全新环境中执行 pip install freqfusion

在 macOS arm64 的仓库目录外，新建 Python 3.12.0 虚拟环境，使用 pip 23.2.1，关闭下载缓存，只使用公共 PyPI。安装前确认没有 PyTorch、NumPy、MMCV 或 FreqFusion。直接执行 `pip install freqfusion`，自动安装了 FreqFusion 0.1.0、PyTorch 2.15.0 和 NumPy 2.5.5。安装报告中的 wheel 来自 `files.pythonhosted.org`，摘要与上表一致。实际导入路径位于虚拟环境内，`pip check` 通过，环境中仍无 MMCV。

- 从 `freqfusion` 和原入口 `FreqFusion` 导入得到同一个类。启用特征重采样后，三路输出尺寸正确，两个输入和全部可训练参数的梯度均为有限值。
- 用本次生成的权重模拟检测器中的 `neck.alignment.0`，保存再严格加载，三路输出逐值相同。另与 2024 年原版反射填充实现对照，严格加载 23 个键，三种尺寸的九个输出全部相同。真实训练权重的验证范围见上文 RTX 3090 测试。
- 对独立 CARAFE 传入两组仅中心位置为 1 的掩码。函数和模块的结果都与预期的两倍最近邻上采样逐值相同。输入梯度均为 4，掩码梯度有限且存在非零值。
- 补装 pytest 后，在仓库外对已安装的包执行测试，23 项通过，43 项因本机没有 CUDA 跳过。`python -m freqfusion.compile --device mps` 在 Apple GPU 上完成 Metal FP32 编译，前向和反向校验均通过。
- PyPI 项目页的说明与仓库中 `docs/pypi.md` 相同。按页面的快速示例运行，掩码尺寸为 1×25×32×32，融合后的两路特征和单独调用 CARAFE 的输出尺寸均为 1×64×32×32。
