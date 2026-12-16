import argparse
from functools import partial
from statistics import median

import torch

from freqfusion import carafe


# (N, C, H, W, kernel_size, group_size, scale_factor)
CASES = {
    "mask-9": (1, 9, 32, 48, 5, 1, 2),
    "mask-25": (1, 25, 32, 48, 5, 1, 2),
    "compressed-64": (1, 64, 64, 96, 3, 1, 1),
    "fpn-up": (1, 256, 50, 84, 5, 1, 2),
    "fpn-high": (1, 256, 100, 168, 3, 1, 1),
    "grouped": (2, 128, 40, 60, 5, 4, 2),
}


def _events(call, iterations):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        call()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / iterations


def _capture(call):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    return graph.replay


def _measure(calls, args):
    for call in calls:
        for _ in range(args.warmup):
            call()
    torch.cuda.synchronize()
    if args.timing == "graph":
        calls = tuple(_capture(call) for call in calls)
    samples = [[], []]
    for trial in range(args.trials):
        for index in (0, 1) if trial % 2 == 0 else (1, 0):
            samples[index].append(_events(calls[index], args.iterations))
    return tuple(median(values) for values in samples)


def _benchmark_case(mmcv_carafe, case, dtype, mode, args):
    n, c, h, w, k, g, s = case
    training = mode == "training"
    x = torch.randn((n, c, h, w), device="cuda", dtype=dtype, requires_grad=training)
    logits = torch.randn((n, g, k * k, h * s, w * s), device="cuda")
    masks = logits.softmax(dim=2).flatten(1, 2).to(dtype).requires_grad_(training)
    grad = torch.randn((n, c, h * s, w * s), device="cuda", dtype=dtype) if training else None

    def run(operator):
        output = operator(x, masks, k, g, s)
        if training:
            return (output, *torch.autograd.grad(output, (x, masks), grad))
        return (output,)

    native = partial(run, carafe)
    baseline = partial(run, mmcv_carafe)
    for expected, actual in zip(baseline(), native()):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if args.require_native:
        from freqfusion._carafe_triton import _launcher

        if _launcher(x.device, dtype, x.shape, k, g, s, training) is None:
            raise RuntimeError("未启用 C++ 调用层，请检查 Ninja 和 C++ 编译器。")
    return _measure((baseline, native), args)


def main():
    parser = argparse.ArgumentParser(description="用真实的 MMCV CUDA 算子对照测速。")
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--dtype", choices=("fp32", "fp16", "both"), default="both")
    parser.add_argument("--mode", choices=("forward", "training", "both"), default="both")
    parser.add_argument("--timing", choices=("eager", "graph"), default="eager")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--min-speedup", type=float, help="任意一项低于该倍率时返回失败。")
    parser.add_argument("--require-native", action="store_true", help="确认可选的 C++ 调用层可用。")
    args = parser.parse_args()
    if min(args.warmup, args.iterations, args.trials) < 1:
        parser.error("--warmup、--iterations 和 --trials 必须为正整数")
    if not torch.cuda.is_available():
        parser.error("需要一张可用的 NVIDIA CUDA GPU")

    try:
        import mmcv
        from mmcv.ops import carafe as mmcv_carafe
        import triton
    except ImportError as exc:
        parser.error(f"测速环境需要 Triton 和已编译 CUDA 算子的 MMCV: {exc}")

    torch.manual_seed(2024)
    print(f"GPU={torch.cuda.get_device_name()} torch={torch.__version__} "
          f"CUDA={torch.version.cuda} mmcv={mmcv.__version__} triton={triton.__version__} "
          f"timing={args.timing} warmup={args.warmup} iterations={args.iterations} trials={args.trials} "
          f"require_native={args.require_native} atol=0 rtol=0",
          flush=True)
    print("case,dtype,mode,N,C,H,W,K,G,S,mmcv_ms,freqfusion_ms,speedup", flush=True)
    dtypes = {"fp32": torch.float32, "fp16": torch.float16}
    dtype_names = tuple(dtypes) if args.dtype == "both" else (args.dtype,)
    modes = ("forward", "training") if args.mode == "both" else (args.mode,)
    below_target = []
    for name in args.cases:
        for dtype_name in dtype_names:
            for mode in modes:
                case = CASES[name]
                with torch.set_grad_enabled(mode == "training"):
                    baseline, native = _benchmark_case(mmcv_carafe, case, dtypes[dtype_name], mode, args)
                speedup = baseline / native
                shape = ",".join(map(str, case))
                print(f"{name},{dtype_name},{mode},{shape},{baseline:.6f},{native:.6f},{speedup:.3f}",
                      flush=True)
                if args.min_speedup is not None and speedup < args.min_speedup:
                    below_target.append(f"{name}/{dtype_name}/{mode} ({speedup:.3f}×)")
    if below_target:
        raise SystemExit(f"低于 {args.min_speedup:g}×: {', '.join(below_target)}")


if __name__ == "__main__":
    main()
