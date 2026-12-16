"""Triton 的可选调用层。只在首次使用合适的 CUDA 输入时加载。"""

import functools
import os
from pathlib import Path
import re
import shutil
import warnings

import torch
import triton


@functools.lru_cache(maxsize=1)
def _load_launcher():
    if os.environ.get("FREQFUSION_DISABLE_NATIVE") == "1" or os.environ.get("TRITON_INTERPRET") == "1":
        return None
    include = Path(triton.__file__).resolve().parent / "backends/nvidia/include"
    if (not shutil.which("ninja") or not shutil.which(os.environ.get("CXX", "c++"))
            or not (include / "cuda_runtime.h").exists()):
        return None
    try:
        from torch.utils.cpp_extension import load

        version = re.sub(r"\W", "_", torch.__version__)
        return load(
            name=f"freqfusion_carafe_{version}",
            sources=[str(Path(__file__).with_suffix(".cpp"))],
            extra_include_paths=[str(include)],
            extra_cflags=["-O2"],
            extra_ldflags=["-lc10_cuda", "-l:libcuda.so.1"],
        )
    except (ImportError, OSError, RuntimeError) as exc:
        warnings.warn(f"Could not build the optional CARAFE launcher. Using Triton directly. {exc}",
                      RuntimeWarning, stacklevel=2)
        return None


def _launch_config(compiled, grid):
    # 对未知版本的参数布局回退到 Triton 自带的调用方式。
    meta = compiled.metadata
    if any(getattr(meta, field, 0) for field in ("global_scratch_size", "profile_scratch_size")):
        return None
    entry = re.search(r"\.entry\s+\w+\s*\(([^)]*)\)", compiled.asm["ptx"])
    if not entry:
        return None
    params = entry.group(1).split(",")
    if not 3 <= len(params) <= 5 or any(".param .u64" not in p for p in params):
        return None
    # 让 Triton 在正确设备上加载二进制并设置动态共享内存。
    compiled[(grid[0], 1, 1)]
    return [compiled.function, grid[0], meta.num_warps * 32, meta.shared]


def _strides(c, h, w):
    return c * h * w, h * w, w, 1


def make_launcher(specs, device, dtype, shape, kernel, groups, scale, training):
    extension = _load_launcher()
    if extension is None:
        return None
    _, c, h, w = shape
    xs = _strides(c, h, w)
    ms = _strides(groups * kernel**2, h * scale, w * scale)
    gs = _strides(c, h * scale, w * scale)
    strides = ((xs, ms), (gs, ms), (gs, xs))
    plan = []
    with torch.cuda.device(device):
        for spec, (left, right) in zip(specs if training else specs[:1], strides):
            fn, grid, dims, tile, warps = spec
            # 只用类型和步长编译，缓存中不保存输入或梯度张量。
            compiled = fn.warmup(dtype, dtype, dtype, *dims, *left, *right, *tile,
                                 grid=grid, num_warps=warps, enable_fp_fusion=False)
            config = _launch_config(compiled, grid)
            if config is None:
                return None
            plan.extend(config)
    return extension.make(plan)
