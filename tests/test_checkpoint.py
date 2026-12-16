import inspect

import pytest
import torch

from freqfusion import FreqFusion, checkpoint_prefixes


@pytest.mark.parametrize("direction,norm,window", [
    ("sim", True, False), ("sim_concat", False, False), ("sim_concat", True, True)
])
def test_checkpoint_file_and_strict_subtree(tmp_path, direction, norm, window):
    torch.manual_seed(31)
    model = FreqFusion(16, 32, compressed_channels=16, feature_resample=True,
                       feature_resample_group=2, feature_resample_norm=norm,
                       direction_feat=direction, hamming_window=window).eval()
    keys = ["module.decode_head.freqfusions.0", "module.decode_head.freqfusions.1"]
    weights = {f"{prefix}.{name}": value for prefix in keys for name, value in model.state_dict().items()}
    weights["module.backbone.weight"] = torch.zeros(3)
    ckpt = tmp_path / "original.pth"
    torch.save({"state_dict": weights}, ckpt)
    if "weights_only" not in inspect.signature(torch.load).parameters:
        with pytest.raises(TypeError, match="weights_only"):
            checkpoint_prefixes(ckpt)
        ckpt = {"state_dict": weights}
    assert checkpoint_prefixes(ckpt) == keys
    with pytest.raises(ValueError, match="Select one"):
        FreqFusion.from_checkpoint(ckpt)
    loaded = FreqFusion.from_checkpoint(ckpt, prefix=keys[1]).eval()
    high = torch.randn(1, 16, 10, 14)
    low = torch.randn(1, 32, 5, 7)
    with torch.no_grad():
        for a, b in zip(model(high, low), loaded(high, low)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    weights[keys[1] + ".extra"] = torch.ones(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        FreqFusion.from_checkpoint(weights, prefix=keys[1])
    del weights[keys[0] + ".content_encoder.bias"]
    with pytest.raises(RuntimeError, match="Missing key"):
        FreqFusion.from_checkpoint(weights, prefix=keys[0])


def test_single_layer_numpy_and_explicit_config():
    model = FreqFusion(8, 12, compressed_channels=8, hr_residual=False,
                       lowpass_kernel=3, use_high_pass=False, comp_feat_upsample=False).double()
    weights = {k: v.numpy() for k, v in model.state_dict().items()}
    assert checkpoint_prefixes(weights) == [""]
    loaded = FreqFusion.from_checkpoint({"model": weights}, hr_residual=False)
    assert loaded.hr_residual is False
    assert not loaded.use_high_pass
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[name], rtol=0, atol=0)


def test_legacy_padding_is_explicit():
    torch.manual_seed(43)
    model = FreqFusion(4, 8, compressed_channels=8).eval()
    legacy = FreqFusion.from_checkpoint(model.state_dict(), carafe_mode="legacy").eval()
    high = torch.ones(1, 4, 12, 12)
    low = torch.ones(1, 8, 6, 6)
    with torch.no_grad():
        expected = legacy(high, low)[2]
        assert not torch.equal(model(high, low)[2], expected)
        torch.testing.assert_close(expected, torch.ones_like(expected))
    with pytest.raises(ValueError, match="carafe_mode"):
        FreqFusion(4, 8, carafe_mode="unknown")
