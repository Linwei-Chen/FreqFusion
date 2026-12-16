# FreqFusion

[Frequency-aware Feature Fusion for Dense Image Prediction](https://github.com/Linwei-Chen/FreqFusion)
提供论文中的 FreqFusion 特征融合模块和独立的 CARAFE 算子。两者都支持训练和推理，只需要 PyTorch 和 NumPy，无需安装 MMCV。

## 安装与使用

```bash
python -m pip install freqfusion
```

如需指定 GPU 版本，请先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择与本机匹配的 PyTorch。

```python
import torch
from freqfusion import FreqFusion, carafe

high = torch.randn(1, 64, 32, 32)
low = torch.randn(1, 64, 16, 16)
model = FreqFusion(hr_channels=64, lr_channels=64)
mask, high_out, low_out = model(high, low)
assert high_out.shape == low_out.shape == high.shape

# 也可以单独调用算子。每个输出位置有 5×5 个权重。
weights = torch.randn(1, 25, 32, 32).softmax(dim=1)
out = carafe(low, weights, kernel_size=5, group_size=1, scale_factor=2)
```

## 复用 checkpoint

原版 MMCV 模型默认使用零边界。对独立层，可直接调用 `model.load_state_dict(state_dict, strict=True)`。
若要从整网权重中提取 FreqFusion，可使用以下方法。

```python
from freqfusion import FreqFusion, checkpoint_prefixes

paths = checkpoint_prefixes("model.pth")
print(paths)
block = FreqFusion.from_checkpoint("model.pth", prefix=paths[0]).eval()
```

旧版单文件在没有 MMCV 时使用反射填充，这类模型需要设置 `carafe_mode="legacy"`。请沿用训练时的配置，边界、残差等选项未保存在参数中。整网的骨干网络和任务头仍需使用相应框架。加载文件需要支持 `weights_only=True` 的 PyTorch，也可以传入已读取的权重字典。

## 可选加速与本地编译

Linux 上支持 Triton 的 NVIDIA GPU 可选用以下命令。首次调用按需编译，也可以事先为常用输入尺寸编译并校验。

```bash
python -m pip install "freqfusion[cuda]"
python -m freqfusion.compile --device cuda --shape 1 64 32 32 --kernel-size 5 --scale-factor 2
```

指定 `--require-native` 可要求同时构建 C++ 调用层。支持 Metal 编译的 Mac 可使用 `python -m freqfusion.compile --device mps`。CPU 无需额外编译。要从源码包安装，运行 `python -m pip install --no-binary=freqfusion freqfusion`。

参阅 [完整说明与性能数据](https://github.com/Linwei-Chen/FreqFusion#standalone-carafe) 和 [发布验证记录](https://github.com/Linwei-Chen/FreqFusion/blob/main/docs/release-verification.md)。不同硬件、精度和模型配置的运行时间与舍入误差可能不同。
