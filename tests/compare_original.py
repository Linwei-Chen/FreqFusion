"""按固定提交读取原版源码，独立生成 checkpoint 或检查现有 checkpoint。

在完整的 Git 仓库中运行 python tests/compare_original.py --variant legacy --device cpu。
其余版本直接使用原版 MMCV CUDA 扩展。测试不依赖新版类模拟原版类。
"""

import argparse
from contextlib import nullcontext, redirect_stdout
import hashlib
import io
import inspect
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch

from freqfusion import FreqFusion, checkpoint_prefixes


REVISION = "a789c1759e52304842ed4f7a99de2e05ae27b2f5"
ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "root": ("FreqFusion.py", "5852efce406681ce6f3f7763ff8e034cab44f93cb0fdda0114130bc4c8c97e42"),
    "segnext": ("SegNeXt/mmseg/models/decode_heads/FreqFusion.py",
                "c579eb7f2bbc8a358c589c3a5d3eb7ec091a704f94bad2a1db1a32642a226dfe"),
    "mmdet": ("mmdetection/mmdet/models/necks/FreqFusion.py",
              "886e2d0068d2c1ce8f054ad12b4337e990a43a64220b29c978c4eec8057c12d7"),
    "mask2former": ("Mask2Former/mask2former/modeling/pixel_decoder/FreqFusion.py",
                    "8a2f63309f5e962c03e084984db8fc87f22d038b03d8fed83692680cd514d36a"),
}
# 使用论文仓库的默认设置。SegNeXt-T 两层在解码头中顺序连接。
CASES = {
    "root": [("", 32, 64, 16, True, True)],
    "legacy": [("", 32, 64, 16, True, True)],
    "segnext": [("decode_head.freqfusions.0", 160, 256, 104, False, True),
                ("decode_head.freqfusions.1", 64, 416, 120, False, True)],
    "mmdet": [(f"neck.alignment.{i}", 256, 256, 64, True, True) for i in range(4)],
    "panoptic": [(f"neck.alignment.{i}", 256, 256, 64, True, False) for i in range(4)],
    "mask2former": [("sem_seg_head.pixel_decoder.freqfusions.0", 256, 256, 64, False, False)],
}


def original_class(variant, reference_dir):
    source_name = {"legacy": "root", "panoptic": "mmdet"}.get(variant, variant)
    path, digest = SOURCES[source_name]
    if reference_dir:
        source = (reference_dir / path).read_bytes()
    else:
        source = subprocess.check_output(["git", "show", f"{REVISION}:{path}"], cwd=ROOT)
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError(f"Unexpected original source in {path}")
    namespace = {"__name__": "freqfusion_original"}
    # 仅对 2024 年备用算子隐藏 MMCV，确保进入原始反射填充分支。
    context = patch.dict(sys.modules, {"mmcv": None, "mmcv.ops.carafe": None})
    with context if variant == "legacy" else nullcontext():
        exec(compile(source, path, "exec"), namespace)
    return namespace["FreqFusion"]


def _read_weights(source, generated):
    if "weights_only" in inspect.signature(torch.load).parameters:
        return torch.load(source, map_location="cpu", weights_only=True)
    # 旧 PyTorch 只读取本脚本刚保存的样例，外部权重由调用方在可信环境读取。
    if generated:
        return torch.load(source, map_location="cpu")
    raise RuntimeError("Use PyTorch with weights_only=True for checkpoint files or pass a loaded dict")


@torch.no_grad()
def _compare_pyramid(models, upgraded, device):
    # 与原版 FPN 的 forward 一样，创建四层逐级变小的侧向特征并从最小层向上融合。
    inputs = [torch.randn(1, 256, 32 >> i, 48 >> i, device=device) for i in range(4)]

    def fuse(blocks):
        levels = list(inputs)
        for i in range(2, -1, -1):
            _, high, low = blocks[f"neck.alignment.{i}"](levels[i], levels[i + 1])
            levels[i] = high + low
        return levels

    for actual, expected in zip(fuse(upgraded), fuse(models)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print("top-down FPN fusion exact")


def compare(variant, device, reference_dir, source, workdir):
    original = original_class(variant, reference_dir)
    models = {}
    replacements = {}
    generated = source is None
    arrays = {}
    for name, hr, lr, compressed, hamming, norm in CASES[variant]:
        model = original(hr, lr, compressed_channels=compressed, feature_resample=True,
                         hamming_window=hamming, feature_resample_norm=norm).to(device)
        models[name] = model
        if source is None:
            with redirect_stdout(io.StringIO()):
                outputs = model(torch.randn(1, hr, 12, 16, device=device),
                                torch.randn(1, lr, 6, 8, device=device))
            loss = sum(value.square().mean() for value in outputs)
            loss.backward()
            with torch.no_grad():
                for param in model.parameters():
                    param.add_(param.grad, alpha=-0.01)
            arrays.update({(name + "." if name else "") + key: val.detach().cpu()
                           for key, val in model.state_dict().items()})
    if source is None:
        source = workdir / (variant + ".pth")
        torch.save({"model" if variant == "mask2former" else "state_dict": arrays}, source)

    data = source if isinstance(source, dict) else _read_weights(source, generated)
    weights = data.get("state_dict", data.get("model", data))
    paths = checkpoint_prefixes(data)
    for name, model in models.items():
        selected = [key for key in paths if key == name or key == "module." + name]
        if len(selected) != 1:
            raise ValueError(f"Cannot find {name!r} in {paths!r}")
        prefix = selected[0]
        start = prefix + "." if prefix else ""
        state = {k[len(start):]: v for k, v in weights.items() if k.startswith(start)}
        model.load_state_dict(state, strict=True)
        model.eval()
        upgraded = FreqFusion.from_checkpoint(data, prefix=prefix,
                                              carafe_mode="legacy" if variant == "legacy" else "mmcv")
        upgraded.to(device).eval()
        replacements[name] = upgraded
        assert model.state_dict().keys() == upgraded.state_dict().keys()
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, upgraded.state_dict()[key], rtol=0, atol=0)
        with torch.no_grad(), redirect_stdout(io.StringIO()):
            sizes = [(5, 7), (8, 10), (16, 16)]
            if not generated:
                sizes.append((32, 35))
            for h, w in sizes:
                high = torch.randn(1, model.hr_channel_compressor.in_channels, h*2, w*2, device=device)
                low = torch.randn(1, model.lr_channel_compressor.in_channels, h, w, device=device)
                expected = model(high, low)
                actual = upgraded(high, low)
                for output, reference in zip(actual, expected):
                    torch.testing.assert_close(output, reference, rtol=0, atol=0)
        print(f"{variant} {prefix!r} strict=True, {len(state)} keys, {len(sizes)} input sizes × 3 outputs exact")

    if variant in ("mmdet", "panoptic"):
        _compare_pyramid(models, replacements, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=[*CASES, "all"], default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path, help="不指定时由原版代码训练一步后保存权重")
    parser.add_argument("--reference-dir", type=Path, help="无 Git 时指定原版源码的根目录")
    args = parser.parse_args()
    if args.checkpoint and args.variant == "all":
        parser.error("请指定与权重对应的 --variant")
    torch.manual_seed(2024)
    with tempfile.TemporaryDirectory() as tmp:
        for variant in CASES if args.variant == "all" else [args.variant]:
            compare(variant, args.device, args.reference_dir, args.checkpoint, Path(tmp))


if __name__ == "__main__":
    main()
