from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

from src.backbones.registry import BackboneWrapper
from src.models.simple_fpn import SimpleFPN


class ViTDetBackbone(nn.Module):
    def __init__(self, backbone_wrapper: BackboneWrapper, fpn_channels: int = 256,
                 use_fg_mod: bool = False):
        super().__init__()
        self.body = backbone_wrapper
        self.fpn = SimpleFPN(
            in_channels=backbone_wrapper.info.feature_map_dim,
            out_channels=fpn_channels,
        )
        self.out_channels = fpn_channels

        self.fg_mod = None
        if use_fg_mod:
            from src.foreground.pooling import ForegroundModulation
            self.fg_mod = ForegroundModulation(eps=0.1)

        self._fg_masks: torch.Tensor | None = None

    def set_fg_masks(self, fg_masks: torch.Tensor) -> None:
        self._fg_masks = fg_masks

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        feat = self.body.extract_feature_map(x)

        if self.fg_mod is not None and self._fg_masks is not None:
            fg = self._fg_masks.to(feat.device)
            feat = self.fg_mod(feat, fg)
            self._fg_masks = None

        fpn_feats = self.fpn((feat,))
        return OrderedDict([(str(i), f) for i, f in enumerate(fpn_feats)])


def build_detection_model(
    backbone: BackboneWrapper,
    num_classes: int,
    fpn_channels: int = 256,
    freeze_backbone: bool = False,
    use_fg_mod: bool = False,
) -> FasterRCNN:
    if freeze_backbone:
        backbone.freeze()

    vit_backbone = ViTDetBackbone(backbone, fpn_channels, use_fg_mod=use_fg_mod)

    anchor_generator = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 4,
    )
    roi_pooler = MultiScaleRoIAlign(
        featmap_names=["0", "1", "2", "3"],
        output_size=7,
        sampling_ratio=2,
    )

    img_size = backbone.info.image_size

    model = FasterRCNN(
        vit_backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        min_size=img_size,
        max_size=img_size,
    )
    model.transform.size_divisible = backbone.info.patch_size
    return model
