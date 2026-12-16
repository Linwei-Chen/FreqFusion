import functools
import os
import subprocess
import sys
import warnings

import torch
from torch import nn

from ._carafe_torch import carafe_torch


@functools.lru_cache(maxsize=1)
def _triton_carafe():
    try:
        import triton
    except (ImportError, OSError):
        return None
    major = getattr(triton, "__version__", "0").partition(".")[0]
    if not major.isdecimal() or int(major) < 3:
        return None
    try:
        from ._carafe_triton import triton_carafe
    except (ImportError, OSError):
        return None

    return triton_carafe


def _is_build_error(exc):
    # 仅处理编译工具链问题，显存不足和内核运行错误必须原样报告。
    if isinstance(exc, (ImportError, OSError, subprocess.CalledProcessError)):
        return True
    if type(exc).__module__.startswith("triton.") and type(exc).__name__ in {
        "CompilationError", "PTXASError", "UnsupportedLanguageConstruct", "OutOfResources",
    }:
        return True
    return isinstance(exc, RuntimeError) and any(
        message in str(exc) for message in (
            "Failed to find C compiler", "Cannot find ptxas", "Cannot find Triton",
            "Could not find a suitable compiler", "Failed to compile C extension",
        )
    )


def _supports_triton(features, kernel_size, scale_factor):
    return (
        features.is_cuda
        and sys.platform == "linux"
        and getattr(torch.version, "hip", None) is None
        and features.dtype in (torch.float16, torch.float32, torch.float64)
        and kernel_size in (1, 3, 5, 7)
        and scale_factor in (1, 2, 3)
        and features.numel() > 0
        and torch.cuda.get_device_capability(features.device)[0] >= 8
    )


def carafe(features, masks, kernel_size, group_size=1, scale_factor=1, *, backend="auto"):
    """用每个输出位置的掩码重组输入特征，沿用 MMCV CARAFE 的参数顺序。

    features 的形状为 [N, C, H, W]，masks 为 [N, G*K*K, H*S, W*S]。
    每组连续的 C/G 个通道共享一组按行排列的 K×K 权重。
    图像外的采样点贡献为零。调用方负责决定是否归一化掩码。
    """
    if not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if not isinstance(scale_factor, int) or scale_factor < 1:
        raise ValueError("scale_factor must be a positive integer")
    if features.ndim != 4 or masks.ndim != 4:
        raise ValueError("features and masks must be 4-D tensors")
    batch, channels, height, width = features.shape
    if min(channels, height, width) < 1 or channels % group_size:
        raise ValueError("C, H and W must be positive, and C must be divisible by group_size")
    expected_shape = (batch, group_size * kernel_size**2, height * scale_factor, width * scale_factor)
    if masks.shape != expected_shape:
        raise ValueError(f"masks must have shape {expected_shape}, got {tuple(masks.shape)}")
    if features.device != masks.device or features.dtype != masks.dtype:
        raise ValueError("features and masks must have the same device and dtype")
    if features.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("features and masks must be FP16, BF16, FP32, or FP64")
    if backend == "auto":
        backend = os.environ.get("FREQFUSION_BACKEND", "auto")
    if backend not in ("auto", "torch", "triton"):
        raise ValueError("backend must be 'auto', 'torch', or 'triton'")

    if backend != "torch" and _supports_triton(features, kernel_size, scale_factor):
        launch = _triton_carafe()
        if launch is not None:
            try:
                return launch(features, masks, kernel_size, group_size, scale_factor, backend == "auto")
            except Exception as exc:
                if backend != "auto" or not _is_build_error(exc):
                    raise
                warnings.warn(f"CARAFE compilation failed. Using PyTorch. {exc}", RuntimeWarning, stacklevel=2)
    if backend == "triton":
        raise RuntimeError("Triton CARAFE is unavailable for these inputs or this installation")
    return carafe_torch(features, masks, kernel_size, group_size, scale_factor)


class CARAFE(nn.Module):
    """接受特征和掩码的 CARAFE 模块。"""

    def __init__(self, kernel_size, group_size, scale_factor, *, backend="auto"):
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.scale_factor = scale_factor
        self.backend = backend

    def forward(self, features, masks):
        return carafe(features, masks, self.kernel_size, self.group_size, self.scale_factor,
                      backend=self.backend)
