from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

from src.backbones.registry import BackboneWrapper
from src.tasks.detection.model import ViTDetBackbone


def build_instance_seg_model(
    backbone: BackboneWrapper,
    num_classes: int,
    fpn_channels: int = 256,
    freeze_backbone: bool = False,
    image_size: int | None = None,
) -> MaskRCNN:
    if freeze_backbone:
        backbone.freeze()

    vit_backbone = ViTDetBackbone(backbone, fpn_channels)

    anchor_generator = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 4,
    )
    roi_pooler = MultiScaleRoIAlign(
        featmap_names=["0", "1", "2", "3"],
        output_size=7,
        sampling_ratio=2,
    )
    mask_roi_pooler = MultiScaleRoIAlign(
        featmap_names=["0", "1", "2", "3"],
        output_size=14,
        sampling_ratio=2,
    )

    img_size = image_size or backbone.info.image_size

    model = MaskRCNN(
        vit_backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        mask_roi_pool=mask_roi_pooler,
        min_size=img_size,
        max_size=img_size,
    )
    model.transform.size_divisible = backbone.info.patch_size
    return model


class SemanticSegModel(nn.Module):
    def __init__(
        self,
        backbone: BackboneWrapper,
        hidden_dim: int = 256,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        in_channels = backbone.info.feature_map_dim

        if freeze_backbone:
            backbone.freeze()

        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 3, padding=1),
            nn.GroupNorm(32, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GroupNorm(32, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, 1),
        )

    def forward(
        self, x: torch.Tensor, target_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        if target_size is None:
            target_size = (x.shape[2], x.shape[3])

        feat = self.backbone.extract_feature_map(x)
        logits = self.decoder(feat)
        logits = F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)
        return logits

    def compute_loss(
        self, logits: torch.Tensor, masks: torch.Tensor,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, masks)
        probs = torch.sigmoid(logits)
        intersection = (probs * masks).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + masks.sum(dim=(2, 3))
        dice = 1.0 - (2.0 * intersection + 1e-8) / (union + 1e-8)
        return bce + dice.mean()
