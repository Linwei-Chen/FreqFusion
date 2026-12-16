import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from freqfusion import CARAFE, FreqFusion, carafe
from freqfusion._carafe_torch import _RoundDoubleMask
from freqfusion.ops import _supports_triton, _triton_carafe


FIXTURE_DIR = Path(__file__).with_name("fixtures")


def _assert_carafe_results(actual, expected, *, exact_double=False):
    assert len(actual) == len(expected) == 3
    for result, reference in zip(actual, expected):
        if reference.dtype == torch.float64 and not exact_double:
            rtol, atol = 1e-12, 1e-13
        else:
            rtol, atol = 0, 0
        torch.testing.assert_close(result, reference, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device,backend", [
    ("cpu", "torch"), ("mps", "torch"), ("cuda", "torch"), ("cuda", "triton")
])
def test_carafe_matches_recorded_mmcv_cuda_outputs_and_gradients(device, backend):
    if device == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        pytest.skip("MPS is unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if backend == "triton" and (_triton_carafe() is None or torch.cuda.get_device_capability()[0] < 8):
        pytest.skip("Triton CUDA backend is unavailable")
    with np.load(FIXTURE_DIR / "carafe-mmcv-2.1.0-h20.npz", allow_pickle=False) as data:
        for index, case in enumerate(json.loads(data["manifest"].item())):
            if device == "mps" and data[f"{index}_x"].dtype == np.float64:
                continue
            features, masks, grad, *expected = (
                torch.from_numpy(data[f"{index}_{name}"]).to(device)
                for name in ("x", "m", "dy", "y", "dx", "dm")
            )
            features.requires_grad_()
            masks.requires_grad_()
            # CPU 上沿用 CUDA 路径的 FP64 掩码读取精度以核对记录。
            round_mask = device == "cpu" and masks.dtype == torch.float64
            weights = _RoundDoubleMask.apply(masks) if round_mask else masks
            actual = carafe(features, weights, case["kernel"], case["groups"], case["scale"], backend=backend)
            actual_grads = torch.autograd.grad(actual, (features, masks), grad)
            _assert_carafe_results((actual, *actual_grads), expected, exact_double=backend == "triton")


def test_freqfusion_loads_recorded_mmcv_weights_and_matches_fp32():
    with np.load(FIXTURE_DIR / "freqfusion-legacy-mmcv-2.1.0-h20.npz", allow_pickle=False) as data:
        model = FreqFusion(**json.loads(data["config"].item())).eval()
        state = {name[len("weights."):]: torch.from_numpy(data[name])
                 for name in data.files if name.startswith("weights.")}
        model.load_state_dict(state, strict=True)
        high, low = (torch.from_numpy(data[name]).requires_grad_() for name in ("hr", "lr"))
        outputs = model(high, low)
        grads = torch.autograd.grad(sum(out.square().mean() for out in outputs), (high, low))
        for name, actual in zip(("output.0", "output.1", "output.2", "dhi", "dlo"), (*outputs, *grads)):
            torch.testing.assert_close(actual, torch.from_numpy(data[name]), rtol=2e-5, atol=3e-6)


def _direct_carafe(features, masks, kernel, groups, scale):
    batch, channels, height, width = features.shape
    radius = kernel // 2
    channels_per_group = channels // groups
    output = features.new_zeros((batch, channels, height * scale, width * scale))
    for y in range(height * scale):
        for x in range(width * scale):
            for ky in range(kernel):
                for kx in range(kernel):
                    row, col = y // scale + ky - radius, x // scale + kx - radius
                    if not (0 <= row < height and 0 <= col < width):
                        continue
                    for group in range(groups):
                        start = group * channels_per_group
                        group_slice = slice(start, start + channels_per_group)
                        weight = masks[:, group * kernel**2 + ky * kernel + kx, y, x]
                        output[:, group_slice, y, x] += features[:, group_slice, row, col] * weight[:, None]
    return output


@pytest.mark.parametrize("kernel,groups,scale", [(1, 1, 1), (3, 2, 1), (5, 2, 2), (7, 3, 3)])
def test_layout_and_groups(kernel, groups, scale):
    torch.manual_seed(2024)
    features = torch.randn(2, 6, 3, 2, dtype=torch.double).transpose(-1, -2)
    masks = torch.randn(2, groups * kernel**2, 3 * scale, 2 * scale, dtype=torch.double).transpose(-1, -2)
    expected = _direct_carafe(features, masks, kernel, groups, scale)
    torch.testing.assert_close(CARAFE(kernel, groups, scale)(features, masks), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_border_omits_out_of_image_samples(dtype):
    features = torch.tensor([[[[3.]]]], dtype=dtype, requires_grad=True)
    masks = torch.full((1, 9, 2, 2), float("nan"), dtype=dtype)
    masks[:, 4] = torch.tensor([[1., 2.], [3., 4.]])
    masks.requires_grad_()

    output = carafe(features, masks, 3, 1, 2)
    torch.testing.assert_close(output, torch.tensor([[[[3., 6.], [9., 12.]]]], dtype=dtype))
    feature_grad, mask_grad = torch.autograd.grad(output.sum(), (features, masks))
    torch.testing.assert_close(feature_grad, torch.full_like(features, 10))
    expected_mask_grad = torch.zeros_like(masks)
    expected_mask_grad[:, 4] = 3
    torch.testing.assert_close(mask_grad, expected_mask_grad)


def test_feature_and_mask_gradients():
    features = torch.randn(1, 2, 2, 1, dtype=torch.double, requires_grad=True)
    masks = torch.randn(1, 18, 4, 2, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, m: carafe(x, m, 3, 2, 2), (features, masks))


def test_fp16_feature_gradient_accumulates_subpixels_in_order():
    features = torch.ones((1, 1, 1, 1), dtype=torch.float16, requires_grad=True)
    masks = torch.tensor([8192, 1, -8192, 1], dtype=torch.float16).reshape(1, 1, 2, 2)
    output = carafe(features, masks, 1, 1, 2)
    grad, = torch.autograd.grad(output.sum(), features)
    torch.testing.assert_close(grad, torch.ones_like(features), rtol=0, atol=0)


def test_fp16_mask_gradient_folds_channels_before_reducing():
    features = torch.zeros((1, 66, 1, 1), dtype=torch.float16)
    features[:, :4, 0, 0] = torch.tensor([8192, -8192, 1, 1], dtype=torch.float16)
    features[:, 32] = 1
    features[:, 33:] = 1
    masks = torch.ones((1, 2, 1, 1), dtype=torch.float16, requires_grad=True)
    output = carafe(features, masks, 1, 2, 1)
    grad, = torch.autograd.grad(output.sum(), masks)
    expected = torch.tensor([0, 33], dtype=torch.float16).reshape_as(masks)
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)


def test_cuda_double_mask_rounding_preserves_gradient_precision():
    masks = torch.tensor([1 + 2**-30], dtype=torch.float64, requires_grad=True)
    rounded = _RoundDoubleMask.apply(masks)
    torch.testing.assert_close(rounded, torch.ones_like(masks), rtol=0, atol=0)
    grad, = torch.autograd.grad(rounded, masks, masks.detach())
    torch.testing.assert_close(grad, masks.detach(), rtol=0, atol=0)


def test_validation_and_empty_batch():
    with pytest.raises(ValueError, match="divisible"):
        carafe(torch.empty(1, 3, 2, 2), torch.empty(1, 18, 2, 2), 3, 2, 1)
    with pytest.raises(ValueError, match="masks must have shape"):
        carafe(torch.empty(2, 4, 2, 2), torch.empty(1, 18, 2, 2), 3, 2, 1)
    features = torch.empty(0, 4, 2, 2)
    masks = torch.empty(0, 18, 4, 4)
    assert carafe(features, masks, 3, 2, 2).shape == (0, 4, 4, 4)
    with pytest.raises(RuntimeError, match="Triton CARAFE is unavailable"):
        carafe(features, masks, 3, 2, 2, backend="triton")


def test_auto_falls_back_with_older_triton(monkeypatch):
    import freqfusion.ops as ops

    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="2.1.0"))
    monkeypatch.setattr(ops, "_supports_triton", lambda *args: True)
    _triton_carafe.cache_clear()
    try:
        features = torch.ones(1, 1, 2, 2)
        masks = torch.full_like(features, 2)
        torch.testing.assert_close(carafe(features, masks, 1), masks)
        with pytest.raises(RuntimeError, match="Triton CARAFE is unavailable"):
            carafe(features, masks, 1, backend="triton")
    finally:
        _triton_carafe.cache_clear()


@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_freqfusion_preserves_import_and_trains_with_groups(use_checkpoint):
    from FreqFusion import FreqFusion as LegacyFreqFusion

    assert FreqFusion is LegacyFreqFusion
    model = FreqFusion(8, 16, compressed_channels=8, up_group=2)
    high = torch.randn(1, 8, 6, 10, requires_grad=True)
    low = torch.randn(1, 16, 3, 5, requires_grad=True)
    masks, new_high, new_low = model(high, low, use_checkpoint=use_checkpoint)
    assert masks.shape == (1, 50, 6, 10)
    assert new_high.shape == (1, 8, 6, 10)
    assert new_low.shape == (1, 16, 6, 10)
    (new_high.square().mean() + new_low.square().mean()).backward()
    assert high.grad is not None and high.grad.isfinite().all()
    assert low.grad is not None and low.grad.isfinite().all()
    assert model.content_encoder.weight.grad.isfinite().all()


@pytest.fixture
def mmcv_carafe():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    try:
        from mmcv.ops import carafe as implementation
    except ImportError as exc:
        pytest.skip(f"MMCV with CUDA ops is unavailable: {exc}")
    return implementation


def _gpu_case(shape, kernel, groups, scale, dtype):
    batch, _, height, width = shape
    features = torch.randn(shape, device="cuda", dtype=dtype).requires_grad_()
    logits = torch.randn(batch, groups, kernel**2, height * scale, width * scale, device="cuda")
    masks = logits.softmax(dim=2).flatten(1, 2).to(dtype).requires_grad_()
    grad = torch.randn(batch, shape[1], height * scale, width * scale, device="cuda", dtype=dtype)
    return features, masks, grad


@pytest.mark.parametrize("backend", ["torch", "triton"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape,kernel,groups,scale", [
    ((2, 64, 8, 11), 3, 1, 1),
    ((1, 9, 5, 7), 5, 1, 2),
    ((1, 25, 7, 6), 5, 1, 2),
    ((2, 128, 5, 7), 5, 2, 2),
    ((1, 3, 1, 1), 1, 3, 2),
    ((1, 130, 33, 35), 5, 2, 2),
    ((1, 128, 64, 65), 3, 1, 1),
])
def test_outputs_and_gradients_match_mmcv(mmcv_carafe, dtype, shape, kernel, groups, scale, backend):
    torch.manual_seed(2024)
    features, masks, grad = _gpu_case(shape, kernel, groups, scale, dtype)
    if backend == "triton":
        if not _supports_triton(features, kernel, scale) or _triton_carafe() is None:
            pytest.skip("Triton CUDA backend is unavailable")

    expected = mmcv_carafe(features, masks, kernel, groups, scale)
    actual = carafe(features, masks, kernel, groups, scale, backend=backend)
    expected_grads = torch.autograd.grad(expected, (features, masks), grad)
    actual_grads = torch.autograd.grad(actual, (features, masks), grad)
    _assert_carafe_results((actual, *actual_grads), (expected, *expected_grads))


@pytest.mark.parametrize("backend", ["torch", "triton"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_larger_kernel_and_scale_match_mmcv(mmcv_carafe, dtype, backend):
    torch.manual_seed(2024)
    features, masks, grad = _gpu_case((1, 6, 4, 5), 7, 2, 3, dtype)
    if backend == "triton" and (not _supports_triton(features, 7, 3) or _triton_carafe() is None):
        pytest.skip("Triton CUDA backend is unavailable")
    expected = mmcv_carafe(features, masks, 7, 2, 3)
    actual = carafe(features, masks, 7, 2, 3, backend=backend)
    expected_grads = torch.autograd.grad(expected, (features, masks), grad)
    actual_grads = torch.autograd.grad(actual, (features, masks), grad)
    _assert_carafe_results((actual, *actual_grads), (expected, *expected_grads),
                           exact_double=backend == "triton")


@pytest.mark.parametrize("layout", ["strided", "offset", "expanded_grad", "offset_grad"])
def test_cuda_views_and_gradients_on_another_stream(mmcv_carafe, layout):
    torch.manual_seed(2024)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        features, masks, grad = _gpu_case((2, 66, 4, 7), 5, 2, 2, torch.float32)
        if layout == "strided":
            features, masks, grad = (t.transpose(2, 3) for t in (features, masks, grad))
        if layout == "offset":
            features = features.flatten().repeat(2)[1:1 + features.numel()].view_as(features)
        if layout == "expanded_grad":
            grad = grad[..., :1, :1].expand_as(grad)
        if layout == "offset_grad":
            grad = grad.flatten().repeat(2)[1:1 + grad.numel()].view_as(grad)
        expected = mmcv_carafe(features.contiguous(), masks.contiguous(), 5, 2, 2)
        actual = carafe(features, masks, 5, 2, 2)
        expected_grads = torch.autograd.grad(expected, (features, masks), grad.contiguous())
        actual_grads = torch.autograd.grad(actual, (features, masks), grad)
        _assert_carafe_results((actual, *actual_grads), (expected, *expected_grads))


@pytest.mark.parametrize("only_features", [True, False])
def test_cuda_single_input_gradient(mmcv_carafe, only_features):
    features, masks, grad = _gpu_case((1, 9, 4, 7), 5, 1, 2, torch.float16)
    features.requires_grad_(only_features)
    masks.requires_grad_(not only_features)
    target = features if only_features else masks
    expected = mmcv_carafe(features, masks, 5, 1, 2)
    actual = carafe(features, masks, 5, 1, 2)
    reference, = torch.autograd.grad(expected, target, grad)
    value, = torch.autograd.grad(actual, target, grad)
    torch.testing.assert_close(value, reference, atol=0, rtol=0)


def test_freqfusion_loads_mmcv_weights_and_matches_outputs(mmcv_carafe, monkeypatch):
    torch.manual_seed(2024)
    kwargs = dict(hr_channels=32, lr_channels=64, compressed_channels=16, feature_resample=True)
    high = torch.randn(1, 32, 16, 20, device="cuda", requires_grad=True)
    low = torch.randn(1, 64, 8, 10, device="cuda", requires_grad=True)
    legacy_module = importlib.import_module("FreqFusion")
    with monkeypatch.context() as patch:
        patch.setattr(legacy_module, "carafe", mmcv_carafe)
        original = legacy_module.FreqFusion(**kwargs).cuda().eval()
        expected = original(high, low)
    model = FreqFusion(**kwargs).cuda().eval()
    model.load_state_dict(original.state_dict(), strict=True)
    actual = model(high, low)
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)

    def gradients(outputs, network):
        loss = sum(out.square().mean() for out in outputs)
        return torch.autograd.grad(loss, (high, low, *network.parameters()))

    # grid_sample 的 CUDA 反向可能有微小的并行累加误差。
    for value, reference in zip(gradients(actual, model), gradients(expected, original)):
        torch.testing.assert_close(value, reference, atol=3e-6, rtol=2e-5)


def test_compiler_fallback_and_explicit_backend(monkeypatch):
    import freqfusion.ops as ops

    def fail_build(*args):
        raise RuntimeError("Failed to find C compiler")

    def fail_execution(*args):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(ops, "_supports_triton", lambda *args: True)
    monkeypatch.setattr(ops, "_triton_carafe", lambda: fail_build)
    x = torch.ones(1, 3, 2, 2, requires_grad=True)
    m = torch.ones(1, 1, 2, 2, requires_grad=True)
    with pytest.warns(RuntimeWarning, match="compilation failed"):
        y = carafe(x, m, 1)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    torch.testing.assert_close(m.grad, 3 * torch.ones_like(m))
    with pytest.raises(RuntimeError, match="C compiler"):
        carafe(x, m, 1, backend="triton")
    monkeypatch.setattr(ops, "_triton_carafe", lambda: fail_execution)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        carafe(x, m, 1)
    monkeypatch.setenv("FREQFUSION_BACKEND", "torch")
    torch.testing.assert_close(carafe(x, m, 1), x)
