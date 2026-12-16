# FreqFusion 整网权重

[模型库](https://huggingface.co/Linwei-Chen/FreqFusion) · [下载所有权重的目录](https://huggingface.co/Linwei-Chen/FreqFusion/tree/main/checkpoints) · [逐文件 SHA-256](https://huggingface.co/Linwei-Chen/FreqFusion/resolve/main/checkpoints/SHA256SUMS) · [参数与模块清单](https://huggingface.co/Linwei-Chen/FreqFusion/blob/main/checkpoints/manifest.json)

| 模型 | 骨干网络 | 数据集 | 原训练记录 | 配置 | 整网权重 |
| --- | --- | --- | --- | --- | --- |
| Faster R-CNN | R50 | COCO | 39.5 Box AP | [配置](https://github.com/Linwei-Chen/FreqFusion/blob/main/mmdetection/configs/faster_rcnn/faster_rcnn_r50_fpn_1x_coco_freqfusion.py) | [下载 190.3 MB](https://huggingface.co/Linwei-Chen/FreqFusion/resolve/main/checkpoints/faster_rcnn_r50_fpn_1x_coco_freqfusion.pth?download=true) |
| Faster R-CNN | R101 | COCO | 41.1 Box AP | [配置](https://github.com/Linwei-Chen/FreqFusion/blob/main/mmdetection/configs/faster_rcnn/faster_rcnn_r101_fpn_1x_coco_freqfusion.py) | [下载 267.4 MB](https://huggingface.co/Linwei-Chen/FreqFusion/resolve/main/checkpoints/faster_rcnn_r101_fpn_1x_coco_freqfusion.pth?download=true) |
| Mask R-CNN | R50 | COCO | 36.0 Mask AP | [配置](https://github.com/Linwei-Chen/FreqFusion/blob/main/mmdetection/configs/mask_rcnn/mask_rcnn_r50_fpn_1x_coco_freqfusion.py) | [下载 200.8 MB](https://huggingface.co/Linwei-Chen/FreqFusion/resolve/main/checkpoints/mask_rcnn_r50_fpn_1x_coco_freqfusion.pth?download=true) |
| Mask R-CNN | R101 | COCO | 37.3 Mask AP | [配置](https://github.com/Linwei-Chen/FreqFusion/blob/main/mmdetection/configs/mask_rcnn/mask_rcnn_r101_fpn_1x_coco_freqfusion.py) | [下载 277.1 MB](https://huggingface.co/Linwei-Chen/FreqFusion/resolve/main/checkpoints/mask_rcnn_r101_fpn_1x_coco_freqfusion.pth?download=true) |
| Panoptic FPN | R50 | COCO | 42.7 PQ | [配置](https://github.com/Linwei-Chen/FreqFusion/blob/main/mmdetection/configs/panoptic_fpn/panoptic_fpn_r50_fpn_1x_coco_freqfusion.py) | [下载 207.4 MB](https://huggingface.co/Linwei-Chen/FreqFusion/resolve/main/checkpoints/panoptic_fpn_r50_fpn_1x_coco_freqfusion.pth?download=true) |
| Panoptic FPN | R101 | COCO | 44.1 PQ | [配置](https://github.com/Linwei-Chen/FreqFusion/blob/main/mmdetection/configs/panoptic_fpn/panoptic_fpn_r101_fpn_1x_coco_freqfusion.py) | [下载 283.7 MB](https://huggingface.co/Linwei-Chen/FreqFusion/resolve/main/checkpoints/panoptic_fpn_r101_fpn_1x_coco_freqfusion.pth?download=true) |
| Mask2Former | Swin-B | ADE20K | 55.7 mIoU | [配置](https://github.com/Linwei-Chen/FreqFusion/blob/main/Mask2Former/configs/ade20k/semantic-segmentation/swin/maskformer2_FreqAware_swin_base_IN21k_384_bs16_160k_res640.yaml) | [下载 433.2 MB](https://huggingface.co/Linwei-Chen/FreqFusion/resolve/main/checkpoints/mask2former_swin_b_ade20k_freqfusion.pth?download=true) |
| Mask2Former | Swin-L | ADE20K | 57.0 mIoU | [配置](https://github.com/Linwei-Chen/FreqFusion/blob/main/Mask2Former/configs/ade20k/semantic-segmentation/swin/maskformer2_FreqAware_swin_large_IN21k_384_bs16_160k_res640.yaml) | [下载 867.4 MB](https://huggingface.co/Linwei-Chen/FreqFusion/resolve/main/checkpoints/mask2former_swin_l_ade20k_freqfusion.pth?download=true) |
| Panoptic FPN | R101 （重采样关闭归一化） | COCO | 44.0 PQ | [配置及下方说明](https://github.com/Linwei-Chen/FreqFusion/blob/main/mmdetection/configs/panoptic_fpn/panoptic_fpn_r101_fpn_1x_coco_freqfusion.py) | [下载 283.6 MB](https://huggingface.co/Linwei-Chen/FreqFusion/resolve/main/checkpoints/panoptic_fpn_r101_fpn_1x_coco_freqfusion_nogn.pth?download=true) |

表中的数值来自对应训练日志，按一位小数展示。本次未重跑全量 COCO 或 ADE20K 评测。两份 Panoptic FPN R101 有不同的重采样配置。44.1 PQ 对应仓库默认设置，44.0 PQ 使用相同的基础配置并将 `model.neck.feature_resample_norm` 设为 `False`。Swin-B 采用约 13 万步时的权重，Swin-L 采用约 16 万步时的权重。SegNeXt-T 43.71 的原始训练文件未在本次存档中确认，请使用 [GitHub 上原有的下载入口](https://github.com/Linwei-Chen/FreqFusion#segnext)。

这些 `.pth` 文件保留整网参数及缓冲量，去除了优化器状态、训练路径和日志。MMDetection 使用 `state_dict`，Mask2Former 使用 `model`。运行完整检测或分割模型时，需要相应的原始框架与配置。仅凭本批文件无法精确恢复当时的优化器状态。

## 复用训练好的 FreqFusion 模块

先安装独立模块，选择下面的 Faster R-CNN R50 示例权重。复用单个融合层时无需安装 MMCV。

```bash
pip install freqfusion huggingface_hub
```

```python
import torch
from huggingface_hub import hf_hub_download
from freqfusion import FreqFusion, checkpoint_prefixes

path = hf_hub_download(
    repo_id="Linwei-Chen/FreqFusion",
    filename="checkpoints/faster_rcnn_r50_fpn_1x_coco_freqfusion.pth",
)
weights = torch.load(path, map_location="cpu", weights_only=True)
print(checkpoint_prefixes(weights))
block = FreqFusion.from_checkpoint(weights, prefix="neck.alignment.0").eval()

with torch.no_grad():
    mask, high, low = block(torch.randn(1, 256, 32, 32),
                            torch.randn(1, 256, 16, 16))
print(mask.shape, high.shape, low.shape)
```

预期形状依次为 `[1, 25, 32, 32]`、`[1, 256, 32, 32]`、`[1, 256, 32, 32]`。对于 Mask2Former，改用相应的文件名和 `sem_seg_head.pixel_decoder.freqfusions.0`。文件加载示例需要支持 `weights_only=True` 的 PyTorch。

## 验证范围

九份文件中共 5,843 个张量。导出后逐一回读，键名、形状、数据类型和数值均与原训练文件一致。另用 RTX 3090、PyTorch 1.11.0+cu113、MMCV 1.5.0 和正式版 `freqfusion==0.1.0` 做逐层 FP32 对照，使用未改动的 [MMDetection](https://github.com/Linwei-Chen/FreqFusion/blob/a789c1759e52304842ed4f7a99de2e05ae27b2f5/mmdetection/mmdet/models/necks/FreqFusion.py) 与 [Mask2Former](https://github.com/Linwei-Chen/FreqFusion/blob/a789c1759e52304842ed4f7a99de2e05ae27b2f5/Mask2Former/mask2former/modeling/pixel_decoder/FreqFusion.py) 实现作为参考。

新版指定 `FREQFUSION_BACKEND=torch`。34 个模块都通过了严格加载检查。在 5×7、8×10、16×16、32×35 这四种低分辨率输入尺寸下，逐个比较掩码和两路输出特征，408 个输出张量全部逐值相同。7 份 COCO 模型另通过逐级 FPN 融合检查。该项测试使用随机输入，范围限于融合模块。此前四份权重的 CUDA 加速版测试及算子计时见[发布验收](https://github.com/Linwei-Chen/FreqFusion/blob/main/docs/release-verification.md)。

| 原始框架与任务 | 权重份数 | 融合模块 | 对照输出 | FPN 串联 |
| --- | ---: | ---: | ---: | --- |
| MMDetection · Faster R-CNN | 2 | 8 | 96 / 96 | 2 / 2 |
| MMDetection · Mask R-CNN | 2 | 8 | 96 / 96 | 2 / 2 |
| MMDetection · Panoptic FPN | 3 | 12 | 144 / 144 | 3 / 3 |
| Mask2Former · ADE20K | 2 | 6 | 72 / 72 | 不适用 |

每个模块的三个输出分别为低通掩码、处理后的高分辨率特征和上采样特征。按实际配置使用重采样分组和归一化，输入通道均为 256，压缩通道为 64。高分辨率输入的宽和高是低分辨率输入的两倍。逐层对照使用 `torch.testing.assert_close(rtol=0, atol=0)`。
