"""提取单个 FreqFusion 子模块，保留原始权重名称并严格匹配。"""

from collections.abc import Mapping
from math import isqrt

import torch


_MARKER = "hr_channel_compressor.weight"


def _read(source):
    if not isinstance(source, Mapping):
        try:
            source = torch.load(source, map_location="cpu", weights_only=True)
        except TypeError as exc:
            raise TypeError("Use a PyTorch version with weights_only=True or pass a loaded state_dict") from exc
    if not isinstance(source, Mapping):
        raise ValueError("Expected a state_dict or a checkpoint containing one")
    for key in ("state_dict", "model"):
        if isinstance(source.get(key), Mapping):
            return source[key]
    return source


def checkpoint_prefixes(checkpoint):
    """列出所有 FreqFusion 路径。独立层的路径是空字符串。"""
    return sorted(key[:-len(_MARKER)].rstrip(".") for key in _read(checkpoint)
                  if isinstance(key, str) and (key == _MARKER or key.endswith("." + _MARKER)))


def _infer(state, overrides):
    hr = state[_MARKER]
    low = state["content_encoder.weight"]
    window = state["hamming_lowpass"]
    high = state.get("content_encoder2.weight")
    offset = state.get("dysampler.offset.weight")
    # 原版配置中 scale_factor=1。分组与倍率无法仅根据卷积权重唯一确定。
    factor = overrides.get("scale_factor", 1) ** 2
    groups = overrides.get("up_group", 1)
    if window.ndim == 4:
        kernel = window.shape[-1]
        groups = low.shape[0] // (kernel ** 2 * factor)
    else:
        kernel = overrides.get("lowpass_kernel", isqrt(low.shape[0] // (groups * factor)))
    config = dict(
        hr_channels=hr.shape[1],
        lr_channels=state["lr_channel_compressor.weight"].shape[1],
        compressed_channels=hr.shape[0],
        encoder_kernel=low.shape[-1],
        lowpass_kernel=kernel,
        hamming_window=window.ndim == 4,
        up_group=groups,
        use_high_pass=high is not None,
        comp_feat_upsample=high is not None,
        feature_resample=offset is not None,
    )
    if high is not None:
        config["highpass_kernel"] = isqrt(high.shape[0] // (groups * factor))
    elif window.ndim == 4:
        config["highpass_kernel"] = state["hamming_highpass"].shape[-1]
    if offset is not None:
        config.update(
            feature_resample_group=offset.shape[0] // 8,
            direction_feat="sim" if offset.shape[1] == 8 else "sim_concat",
            feature_resample_norm="dysampler.norm_hr.weight" in state,
        )
    config.update(overrides)
    return config


def load_block(cls, source, prefix, overrides):
    weights = _read(source)
    options = checkpoint_prefixes(weights)
    if prefix is None and len(options) == 1:
        prefix = options[0]
    if prefix is not None:
        prefix = prefix.rstrip(".")
    if prefix not in options:
        raise ValueError(f"Select one FreqFusion prefix from {options!r}, got {prefix!r}")
    start = prefix + "." if prefix else ""
    state = {key[len(start):]: torch.as_tensor(value) for key, value in weights.items()
             if isinstance(key, str) and key.startswith(start)}
    try:
        config = _infer(state, overrides)
    except KeyError as exc:
        raise ValueError(f"Missing FreqFusion weight {start}{exc.args[0]}") from exc
    model = cls(**config).to(dtype=state[_MARKER].dtype)
    model.load_state_dict(state, strict=True)
    return model
