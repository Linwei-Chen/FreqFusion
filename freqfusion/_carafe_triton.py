import functools
import warnings

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _tile(spatial_size: tl.constexpr, tiles_per_image: tl.constexpr, pixels: tl.constexpr):
    block = tl.program_id(0)
    spatial_tiles: tl.constexpr = (spatial_size + pixels - 1) // pixels
    positions = (block % spatial_tiles) * pixels + tl.arange(0, pixels)
    tile = block // spatial_tiles
    return positions, tile % tiles_per_image, (tile // tiles_per_image).to(tl.int64)


@triton.jit
def _accumulate(a, b, total):
    if total.dtype == tl.float16:
        return total + a * b
    return tl.fma(a, b, total)


@triton.jit
def _forward_kernel(
    X, M, Y, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
    G: tl.constexpr, K: tl.constexpr, S: tl.constexpr,
    XS_N: tl.constexpr, XS_C: tl.constexpr, XS_H: tl.constexpr, XS_W: tl.constexpr,
    MS_N: tl.constexpr, MS_C: tl.constexpr, MS_H: tl.constexpr, MS_W: tl.constexpr,
    BC: tl.constexpr, BP: tl.constexpr,
):
    OH: tl.constexpr = H * S
    OW: tl.constexpr = W * S
    CPG: tl.constexpr = C // G
    TILES: tl.constexpr = (CPG + BC - 1) // BC
    p, tile, n = _tile(OH * OW, G * TILES, BP)
    group = tile // TILES
    c = (tile % TILES) * BC + tl.arange(0, BC)
    channel = group * CPG + c
    y, x = p // OW, p % OW
    iy, ix = y // S, x // S
    x_base = X + n * XS_N + channel[:, None] * XS_C
    m_base = M + n * MS_N + group * K * K * MS_C + y * MS_H + x * MS_W
    total = tl.full((BC, BP), 0, Y.dtype.element_ty)

    # 在 NCHW 张量上直接沿空间方向合并访存，掩码在同一组通道内广播。
    for k in tl.static_range(K * K):
        row, col = iy + k // K - K // 2, ix + k % K - K // 2
        valid = (p < OH * OW) & (row >= 0) & (row < H) & (col >= 0) & (col < W)
        value = tl.load(x_base + (row * XS_H + col * XS_W)[None, :],
                        (c < CPG)[:, None] & valid[None, :], other=0)
        weight = tl.load(m_base + k * MS_C, valid, other=0)
        # MMCV 在共享内存中以 FP32 暂存权重，双精度输入也遵循这个规则。
        if Y.dtype.element_ty == tl.float64:
            weight = weight.to(tl.float32).to(tl.float64)
        total = _accumulate(value, weight[None, :], total)

    offsets = (n * C + channel[:, None]) * (OH * OW) + p[None, :]
    tl.store(Y + offsets, total, (c < CPG)[:, None] & (p < OH * OW)[None, :])


@triton.jit
def _feature_grad_kernel(
    DY, M, DX, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
    G: tl.constexpr, K: tl.constexpr, S: tl.constexpr,
    GS_N: tl.constexpr, GS_C: tl.constexpr, GS_H: tl.constexpr, GS_W: tl.constexpr,
    MS_N: tl.constexpr, MS_C: tl.constexpr, MS_H: tl.constexpr, MS_W: tl.constexpr,
    BC: tl.constexpr, BP: tl.constexpr,
):
    OH: tl.constexpr = H * S
    OW: tl.constexpr = W * S
    CPG: tl.constexpr = C // G
    TILES: tl.constexpr = (CPG + BC - 1) // BC
    p, tile, n = _tile(H * W, G * TILES, BP)
    group = tile // TILES
    c = (tile % TILES) * BC + tl.arange(0, BC)
    channel = group * CPG + c
    y, x = p // W, p % W
    g_base = DY + n * GS_N + channel[:, None] * GS_C
    m_base = M + n * MS_N + group * K * K * MS_C
    total = tl.full((BC, BP), 0, DX.dtype.element_ty)

    # 每个线程汇集一个输入位置的贡献，无需原子加法或高分辨率梯度缓冲区。
    for phase in range(S * S):
        partial = tl.full((BC, BP), 0, DX.dtype.element_ty)
        for k in tl.static_range(K * K):
            row = (y + k // K - K // 2) * S + phase // S
            col = (x + k % K - K // 2) * S + phase % S
            valid = (p < H * W) & (row >= 0) & (row < OH) & (col >= 0) & (col < OW)
            grad = tl.load(g_base + (row * GS_H + col * GS_W)[None, :],
                           (c < CPG)[:, None] & valid[None, :], other=0)
            # 从输入位置反查输出位置，掩码的行和列都要反转。
            weight = tl.load(m_base + (K * K - 1 - k) * MS_C + row * MS_H + col * MS_W,
                             valid, other=0)
            if DX.dtype.element_ty == tl.float64:
                weight = weight.to(tl.float32).to(tl.float64)
            partial = _accumulate(grad, weight[None, :], partial)
        total += partial

    offsets = (n * C + channel[:, None]) * (H * W) + p[None, :]
    tl.store(DX + offsets, total, (c < CPG)[:, None] & (p < H * W)[None, :])


@triton.jit
def _scale2_kernel(
    X, M, Y, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
    G: tl.constexpr, K: tl.constexpr, S: tl.constexpr,
    XS_N: tl.constexpr, XS_C: tl.constexpr, XS_H: tl.constexpr, XS_W: tl.constexpr,
    MS_N: tl.constexpr, MS_C: tl.constexpr, MS_H: tl.constexpr, MS_W: tl.constexpr,
    BC: tl.constexpr, BP: tl.constexpr, BACKWARD: tl.constexpr,
):
    CPG: tl.constexpr = C // G
    TILES: tl.constexpr = (CPG + BC - 1) // BC
    p, tile, n = _tile(H * W, G * TILES, BP)
    group = tile // TILES
    c = (tile % TILES) * BC + tl.arange(0, BC)
    channel = group * CPG + c
    y, x = p // W, p % W
    base = X + n * XS_N + channel[:, None] * XS_C
    weights = M + n * MS_N + group * K * K * MS_C
    top = tl.full((BC, BP * 2), 0, Y.dtype.element_ty)
    bottom = tl.full((BC, BP * 2), 0, Y.dtype.element_ty)
    q = (tl.program_id(0) % ((H * W + BP - 1) // BP)) * (BP * 2) + tl.arange(0, BP * 2)
    mask_offset = (q // (W * 2)) * 2 * MS_H + (q % (W * 2)) * MS_W
    image_offset = (q // (W * 2)) * 2 * XS_H + (q % (W * 2)) * XS_W
    out_offset = (q // (W * 2)) * 4 * W + q % (W * 2)
    # 每个输入中心同时处理四个相邻子像素，共享邻域和边界判断。
    for k in tl.static_range(K * K):
        ky = k // K - K // 2
        kx = k % K - K // 2
        valid = (p < H * W) & (y + ky >= 0) & (y + ky < H) & (x + kx >= 0) & (x + kx < W)
        pair = tl.reshape(tl.join(valid, valid), (BP * 2,))
        if BACKWARD:
            loc = base + image_offset[None, :] + (ky * XS_H + kx * XS_W) * 2
            valid_pair = (c < CPG)[:, None] & pair[None, :]
            a = tl.load(loc, valid_pair, other=0)
            b = tl.load(loc + XS_H, valid_pair, other=0)
            w = weights + mask_offset + (K * K - 1 - k) * MS_C + (ky * MS_H + kx * MS_W) * 2
        else:
            loc = base + ((y + ky) * XS_H + (x + kx) * XS_W)[None, :]
            val = tl.load(loc, (c < CPG)[:, None] & valid[None, :], other=0)
            a = tl.reshape(tl.join(val, val), (BC, BP * 2))
            b = a
            w = weights + mask_offset + k * MS_C
        w0 = tl.load(w, pair, other=0)
        w1 = tl.load(w + MS_H, pair, other=0)
        top = _accumulate(a, w0[None, :], top)
        bottom = _accumulate(b, w1[None, :], bottom)

    if BACKWARD:
        tl0, tl1 = tl.split(tl.reshape(top, (BC, BP, 2)))
        bl0, bl1 = tl.split(tl.reshape(bottom, (BC, BP, 2)))
        dst = (n * C + channel[:, None]) * (H * W) + p[None, :]
        tl.store(Y + dst, tl0 + tl1 + bl0 + bl1, (c < CPG)[:, None] & (p < H * W)[None, :])
    else:
        dst = (n * C + channel[:, None]) * (H * W * 4) + out_offset[None, :]
        valid_out = (c < CPG)[:, None] & (q < H * W * 2)[None, :]
        tl.store(Y + dst, top, valid_out)
        tl.store(Y + dst + W * 2, bottom, valid_out)


@triton.jit
def _mask_chunk(total, g_base, x_base, c, valid, active,
                CPG: tl.constexpr, GS_C: tl.constexpr, XS_C: tl.constexpr):
    use_c = (c < CPG)[None, :]
    grad = tl.load(g_base[:, None] + c[None, :] * GS_C, use_c & active[:, None], other=0)
    value = tl.load(x_base[:, None] + c[None, :] * XS_C, use_c & valid[:, None], other=0)
    return _accumulate(grad, value, total)


@triton.jit
def _mask_grad_kernel(
    DY, X, DM, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
    G: tl.constexpr, K: tl.constexpr, S: tl.constexpr,
    GS_N: tl.constexpr, GS_C: tl.constexpr, GS_H: tl.constexpr, GS_W: tl.constexpr,
    XS_N: tl.constexpr, XS_C: tl.constexpr, XS_H: tl.constexpr, XS_W: tl.constexpr,
    LOG_LANES: tl.constexpr, BP: tl.constexpr, REUSE: tl.constexpr,
):
    OH: tl.constexpr = H * S
    OW: tl.constexpr = W * S
    CPG: tl.constexpr = C // G
    LANES: tl.constexpr = 1 << LOG_LANES
    if REUSE:
        # 同一小片像素的多个掩码分量相邻调度，复用对应的输出梯度。
        pid = tl.program_id(0)
        SPAN: tl.constexpr = (OH * OW + BP - 1) // BP
        n = (pid // (G * K * K * SPAN)).to(tl.int64)
        mask_channel = (pid // (SPAN * K * K)) % G * K * K + pid % (K * K)
        p = ((pid // (K * K)) % SPAN) * BP + tl.arange(0, BP)
    else:
        p, mask_channel, n = _tile(OH * OW, G * K * K, BP)
    group, k = mask_channel // (K * K), mask_channel % (K * K)
    y, x = p // OW, p % OW
    row, col = y // S + k // K - K // 2, x // S + k % K - K // 2
    valid = (p < OH * OW) & (row >= 0) & (row < H) & (col >= 0) & (col < W)
    if GS_W == 1 and GS_H == OW:
        g_base = DY + n * GS_N + group * CPG * GS_C + p
    else:
        g_base = DY + n * GS_N + group * CPG * GS_C + y * GS_H + x * GS_W
    x_base = X + n * XS_N + group * CPG * XS_C + row * XS_H + col * XS_W
    lane = tl.arange(0, LANES)
    # 让相邻线程读取相邻像素，避免同一次访存跨越几十张通道平面。
    total = tl.full((BP, LANES), 0, DM.dtype.element_ty)

    if REUSE and BP == 64:
        for c_start in tl.static_range(0, CPG, LANES):
            total = _mask_chunk(total, g_base, x_base, c_start + lane, valid, p < OH * OW, CPG, GS_C, XS_C)
    else:
        for c_start in range(0, CPG, LANES):
            total = _mask_chunk(total, g_base, x_base, c_start + lane, valid, p < OH * OW, CPG, GS_C, XS_C)

    # 两种精度都按 MMCV 的 32 通道规约顺序逐层相加，保留每一步的舍入。
    for bit in tl.static_range(LOG_LANES - 1, -1, -1):
        pairs = tl.reshape(total, (BP, 2, 1 << bit))
        lo, hi = tl.split(tl.permute(pairs, (0, 2, 1)))
        total = lo + hi
    result = tl.reshape(total, (BP,))

    offsets = (n * G * K * K + mask_channel) * (OH * OW) + p
    tl.store(DM + offsets, tl.where(valid, result, 0.), p < OH * OW)


@functools.lru_cache(maxsize=256)
def _specs(shape, kernel, groups, scale, sm86=None):
    batch, channels, height, width = shape
    oh, ow = height * scale, width * scale
    dims = (height, width, channels, groups, kernel, scale)

    def channel_spec(op, h, w, bc, bp):
        tiles = triton.cdiv(channels // groups, bc) * triton.cdiv(h * w, bp)
        return op, (batch * groups * tiles,), dims, (bc, bp), 4

    log_lanes = (min(channels // groups, 32) - 1).bit_length()
    forward = channel_spec(_forward_kernel, oh, ow, 1, 128)
    backward = channel_spec(_feature_grad_kernel, height, width, 2, 64)
    # 在 RTX 30 系列的大特征图上复用邻域，窄通道和其他设备沿用普通分块。
    reuse = sm86 is not None and 32 <= channels // groups <= 256 and oh * ow >= 4096
    if reuse and scale == 2 and kernel == 5:
        tiles = triton.cdiv(channels // groups, 2) * triton.cdiv(height * width, 128)
        grid = (batch * groups * tiles,)
        forward = _scale2_kernel, grid, dims, (2, 128, False), 4
        if sm86 == torch.float32:
            backward = _scale2_kernel, grid, dims, (2, 128, True), 8

    reuse_mask = reuse and channels // groups >= 64
    # 只有双倍上采样的 FP32 大张量需要更宽的线程块。
    wide = reuse_mask and kernel == 5 and scale == 2 and sm86 == torch.float32
    pixels, warps = (128, 4) if wide else (64, 2)
    grid = (batch * groups * kernel**2 * triton.cdiv(oh * ow, pixels),)
    return forward, backward, (_mask_grad_kernel, grid, dims, (log_lanes, pixels, reuse_mask), warps)


def _device_specs(device, dtype, shape, kernel, groups, scale):
    sm86 = None
    if dtype in (torch.float16, torch.float32) and torch.cuda.get_device_capability(device) == (8, 6):
        sm86 = dtype
    return _specs(shape, kernel, groups, scale, sm86)


def _run(spec, left, right, output):
    fn, grid, dims, tile, warps = spec
    fn[grid](left, right, output, *dims, *left.stride(), *right.stride(), *tile,
             num_warps=warps, enable_fp_fusion=False)
    return output


class TritonCARAFE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, masks, kernel, groups, scale, allow_fallback):
        ctx.save_for_backward(features, masks)
        ctx.params = kernel, groups, scale
        ctx.allow_fallback = allow_fallback
        ctx.specs = _device_specs(features.device, features.dtype, features.shape, kernel, groups, scale)
        with torch.cuda.device(features.device):
            output = features.new_empty((*features.shape[:2], *masks.shape[2:]))
            return _run(ctx.specs[0], features, masks, output)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        features, masks = ctx.saved_tensors
        grad_features = grad_masks = None
        try:
            with torch.cuda.device(features.device):
                if ctx.needs_input_grad[0]:
                    grad_features = _run(ctx.specs[1], grad, masks, features.new_empty(features.shape))
                if ctx.needs_input_grad[1]:
                    grad_masks = _run(ctx.specs[2], grad, features, masks.new_empty(masks.shape))
        except Exception as exc:
            from .ops import _is_build_error
            from ._carafe_torch import _feature_grad, _mask_grad

            if not ctx.allow_fallback or not _is_build_error(exc):
                raise
            warnings.warn(f"CARAFE backward compilation failed. Using PyTorch. {exc}", RuntimeWarning)
            if ctx.needs_input_grad[0]:
                weights = masks.float().double() if masks.dtype == torch.float64 else masks
                grad_features = _feature_grad(grad, weights, *ctx.params)
            if ctx.needs_input_grad[1]:
                grad_masks = _mask_grad(features, grad, *ctx.params)
        return grad_features, grad_masks, None, None, None, None


@functools.lru_cache(maxsize=256)
def _launcher(device, dtype, shape, kernel, groups, scale, training):
    from ._carafe_launch import make_launcher

    specs = _device_specs(device, dtype, shape, kernel, groups, scale)
    return make_launcher(specs, device, dtype, shape, kernel, groups, scale, training)


def triton_carafe(features, masks, kernel, groups, scale, allow_fallback=False):
    if (features.is_contiguous() and masks.is_contiguous()
            and (features.data_ptr() | masks.data_ptr()) % 16 == 0):
        training = torch.is_grad_enabled() and (features.requires_grad or masks.requires_grad)
        launch = _launcher(features.device, features.dtype, features.shape, kernel, groups, scale, training)
        if launch is not None:
            return launch(features, masks)
    return TritonCARAFE.apply(features, masks, kernel, groups, scale, allow_fallback)
