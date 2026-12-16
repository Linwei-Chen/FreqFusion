import functools
import warnings

import torch
from torch.nn import functional as F


@functools.lru_cache(maxsize=1)
def _metal_fma():
    # 直接使用 Metal 的融合乘加，避免某些 MPS 版本先将乘积舍入。
    if not hasattr(getattr(torch, "mps", None), "compile_shader"):
        return None
    try:
        return torch.mps.compile_shader("""
            kernel void accumulate(device float* out, device const float* x,
                                   device const float* y, uint i [[thread_position_in_grid]]) {
                out[i] = metal::fma(x[i], y[i], out[i]);
            }
        """)
    except RuntimeError as exc:
        warnings.warn(f"Metal compilation failed. Using the CPU for FP32 CARAFE. {exc}", RuntimeWarning)
        return None


def _axes(tensor, height, width):
    rows = torch.arange(height, device=tensor.device).reshape(height, 1, 1, 1)
    cols = torch.arange(width, device=tensor.device).reshape(1, 1, width, 1)
    return rows, cols


def _accumulate(total, value, weight):
    if total.dtype == torch.float16:
        # 半精度乘法、加法分别舍入。
        return total + value * weight
    if total.dtype == torch.float32 and total.device.type in ("cpu", "cuda"):
        # 某些 addcmul 实现先将乘积舍入为 FP32。提高中间精度，在写回时再舍入。
        # 显式转换三个参数，兼容旧版 PyTorch 的 CPU 实现。
        return total.double().addcmul_(value.double(), weight.double()).float()
    if total.dtype == torch.float32 and total.device.type == "mps" and total.numel():
        _metal_fma().accumulate(total, value.expand_as(total).contiguous(),
                                weight.expand_as(total).contiguous(), threads=total.numel())
        return total
    return torch.addcmul(total, value, weight)


def _forward(features, masks, kernel, groups, scale):
    batch, channels, height, width = features.shape
    channels_per_group = channels // groups
    radius = kernel // 2
    padded = F.pad(features, (radius,) * 4).reshape(
        batch, groups, channels_per_group, height + 2 * radius, width + 2 * radius
    )
    weights = masks.reshape(batch, groups, kernel**2, height, scale, width, scale)
    rows, cols = _axes(features, height, width)
    output = features.new_zeros((batch, groups, channels_per_group, height, scale, width, scale))

    # 逐个邻居广播，避免生成带 kernel² 维度的高分辨率特征图。
    for ky in range(kernel):
        source_y = rows + ky - radius
        valid_y = (0 <= source_y) & (source_y < height)
        for kx in range(kernel):
            source_x = cols + kx - radius
            valid = valid_y & (0 <= source_x) & (source_x < width)
            weight = weights[:, :, ky * kernel + kx].masked_fill(~valid, 0).unsqueeze(2)
            patch = padded[..., ky:ky + height, kx:kx + width][..., :, None, :, None]
            output = _accumulate(output, patch, weight)

    return output.reshape(batch, channels, height * scale, width * scale)


def _feature_grad(grad_output, masks, kernel, groups, scale):
    batch, channels, out_height, out_width = grad_output.shape
    height, width = out_height // scale, out_width // scale
    channels_per_group = channels // groups
    radius = kernel // 2
    padding = (radius * scale,) * 4
    padded_height, padded_width = height + 2 * radius, width + 2 * radius
    padded_grad = F.pad(grad_output, padding).reshape(
        batch, groups, channels_per_group, padded_height, scale, padded_width, scale
    )
    padded_masks = F.pad(masks, padding).reshape(
        batch, groups, kernel**2, padded_height, scale, padded_width, scale
    )

    # 为每个子像素从输出位置反向收集贡献，同一权重窗口的行列索引均反转。
    partial = grad_output.new_zeros((batch, groups, channels_per_group, height, scale, width, scale))
    for ky in range(kernel):
        for kx in range(kernel):
            tap = kernel**2 - 1 - ky * kernel - kx
            grad = padded_grad[..., ky:ky + height, :, kx:kx + width, :]
            weight = padded_masks[:, :, tap, ky:ky + height, :, kx:kx + width, :].unsqueeze(2)
            partial = _accumulate(partial, grad, weight)

    # MMCV 先求每个子像素的和，再按行累加子像素。
    result = grad_output.new_zeros((batch, groups, channels_per_group, height, width))
    for py in range(scale):
        for px in range(scale):
            result = result + partial[..., :, py, :, px]
    return result.reshape(batch, channels, height, width)


def _mask_grad(features, grad_output, kernel, groups, scale):
    batch, channels, height, width = features.shape
    channels_per_group = channels // groups
    radius = kernel // 2
    # MMCV 在 NVIDIA GPU 上让每条线程先累加相隔 32 的通道，再按 16、8、4、2、1 规约。
    lanes = min(32, 1 << (channels_per_group - 1).bit_length())
    chunks = (channels_per_group + lanes - 1) // lanes
    channel_pad = chunks * lanes - channels_per_group
    features = features.reshape(batch, groups, channels_per_group, height, width)
    patches = F.pad(features, (radius, radius, radius, radius, 0, channel_pad)).reshape(
        batch, groups, chunks, lanes, height + 2 * radius, width + 2 * radius
    )
    grad_output = grad_output.reshape(batch, groups, channels_per_group, height * scale, width * scale)
    if channel_pad:
        grad_output = F.pad(grad_output, (0, 0, 0, 0, 0, channel_pad))
    grad_output = grad_output.reshape(batch, groups, chunks, lanes, height, scale, width, scale)
    rows, cols = _axes(features, height, width)
    result = features.new_empty((batch, groups, kernel**2, height, scale, width, scale))

    for ky in range(kernel):
        source_y = rows + ky - radius
        valid_y = (0 <= source_y) & (source_y < height)
        for kx in range(kernel):
            source_x = cols + kx - radius
            valid = valid_y & (0 <= source_x) & (source_x < width)
            patch = patches[..., ky:ky + height, kx:kx + width][..., :, None, :, None]
            partial = features.new_zeros((batch, groups, lanes, height, scale, width, scale))
            for chunk in range(chunks):
                partial = _accumulate(partial, patch[:, :, chunk], grad_output[:, :, chunk])
            offset = lanes // 2
            while offset > 0:
                partial = partial[:, :, :offset] + partial[:, :, offset:]
                offset //= 2
            result[:, :, ky * kernel + kx] = partial.squeeze(2).masked_fill(~valid, 0)

    return result.reshape(batch, groups * kernel**2, height * scale, width * scale)


class _TorchCARAFE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, masks, kernel, groups, scale):
        ctx.save_for_backward(features, masks)
        ctx.params = kernel, groups, scale
        return _forward(features, masks, kernel, groups, scale)

    @staticmethod
    def backward(ctx, grad_output):
        features, masks = ctx.saved_tensors
        grad_features = grad_masks = None
        if ctx.needs_input_grad[0]:
            grad_features = _feature_grad(grad_output, masks, *ctx.params)
        if ctx.needs_input_grad[1]:
            grad_masks = _mask_grad(features, grad_output, *ctx.params)
        return grad_features, grad_masks, None, None, None


class _RoundDoubleMask(torch.autograd.Function):
    @staticmethod
    def forward(ctx, masks):
        # MMCV 的 CUDA 前向和特征反向在 FP32 共享内存中读取掩码。
        return masks.float().double()

    @staticmethod
    def backward(ctx, grad_masks):
        # MMCV 直接用特征和输出梯度计算掩码梯度，保留 FP64。
        return grad_masks


def carafe_torch(features, masks, kernel, groups, scale):
    if features.device.type == "mps" and features.dtype == torch.float32 and (
            features.numel() * scale**2 >= 2**32 or _metal_fma() is None):
        return carafe_torch(features.cpu(), masks.cpu(), kernel, groups, scale).to(features.device)
    if masks.is_cuda and masks.dtype == torch.float64:
        masks = _RoundDoubleMask.apply(masks)
    if torch.is_grad_enabled() and (features.requires_grad or masks.requires_grad):
        return _TorchCARAFE.apply(features, masks, kernel, groups, scale)
    return _forward(features, masks, kernel, groups, scale)
