"""在本机准备 CARAFE 的前向和反向内核，并执行一次校验。"""

import argparse

import torch

from .ops import carafe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="cuda、cuda:1 或 mps")
    parser.add_argument("--shape", nargs=4, type=int, metavar=("N", "C", "H", "W"),
                        default=(1, 64, 16, 16))
    parser.add_argument("--dtype", choices=("float16", "float32", "float64"), default="float32")
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--group-size", type=int, default=1)
    parser.add_argument("--scale-factor", type=int, default=2)
    parser.add_argument("--require-native", action="store_true", help="要求额外编译 CUDA 的 C++ 调用层")
    args = parser.parse_args()
    device = torch.device(args.device)
    n, c, h, w = args.shape
    k, g, s = args.kernel_size, args.group_size, args.scale_factor
    if min(n, c, h, w, k, g, s) < 1 or c % g or k % 2 != 1:
        parser.error("形状和参数必须为正数，通道数应能被组数整除，核尺寸应为奇数。")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("未找到可用的 CUDA 设备。CPU 版安装后可直接使用，无需编译。")
        backend = "triton"
    elif device.type == "mps":
        from ._carafe_torch import _metal_fma

        if args.require_native or args.dtype != "float32":
            parser.error("Metal 只需编译 FP32 乘加，不使用 CUDA 的 C++ 调用层。")
        if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available() or _metal_fma() is None:
            parser.error("当前设备或 PyTorch 不支持编译 Metal。")
        backend = "torch"
    else:
        parser.error("只支持在 CUDA 或 MPS 设备上编译。CPU 版无需编译。")

    dtype = getattr(torch, args.dtype)
    features = torch.ones(args.shape, device=device, dtype=dtype, requires_grad=True)
    masks = torch.zeros((n, g, k*k, h*s, w*s), device=device, dtype=dtype)
    masks[:, :, k*k//2] = 1
    masks = masks.flatten(1, 2).requires_grad_()
    pred = carafe(features, masks, k, g, s, backend=backend)
    dx, dm = torch.autograd.grad(pred, (features, masks), torch.ones_like(pred))
    torch.testing.assert_close(pred, torch.ones_like(pred), rtol=0, atol=0)
    torch.testing.assert_close(dx, torch.full_like(dx, s*s), rtol=0, atol=0)
    center = dm[:, k*k//2::k*k]
    torch.testing.assert_close(center, torch.full_like(center, c//g), rtol=0, atol=0)

    if backend == "triton":
        from ._carafe_triton import _launcher

        compiled = [_launcher(features.device, dtype, features.shape, k, g, s, train)
                    for train in (False, True)]
        native = all(fn is not None for fn in compiled)
        if args.require_native and not native:
            parser.error("C++ 调用层未编译成功。检查 Ninja、C++ 编译器、CUDA 驱动和 Triton。")
        print("CUDA 已使用 Triton，C++ 调用层" + ("已启用" if native else "未启用"))
    else:
        print("已编译 Metal FP32 乘加")
    print(f"前向与反向校验通过，设备 {features.device}，输入 {tuple(args.shape)}，"
          f"{args.dtype}，核 {k}，组 {g}，倍率 {s}")


if __name__ == "__main__":
    main()
