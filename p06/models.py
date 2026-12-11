"""Model architectures: BaselineCNN, ImageNet CNNs, and ViT foundation models with LoRA."""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models


class BaselineCNN(nn.Module):
    """Proposal baseline CNN (no pretrained weights): 3 conv blocks 32/64/128 -> GAP -> Linear."""

    def __init__(self, num_classes: int = 3, in_channels: int = 1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        z = self.gap(z).flatten(1)
        return self.classifier(z)


class LinearWithLoRA(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scaling


def _inject_vit_lora(
    backbone: nn.Module,
    target_substrings: Tuple[str, ...] = ("query", "value", "q_proj", "v_proj"),
    rank: int = 8,
    alpha: float = 16.0,
) -> int:
    """Freeze `backbone` and wrap matching attention projection Linear layers with LoRA."""
    for p in backbone.parameters():
        p.requires_grad = False

    replaced = 0
    for parent_name, module in list(backbone.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if isinstance(child, nn.Linear) and any(t in child_name.lower() or t in full_name.lower() for t in target_substrings):
                setattr(module, child_name, LinearWithLoRA(child, rank=rank, alpha=alpha))
                replaced += 1
    if replaced == 0:
        raise RuntimeError("LoRA injection found 0 matching attention projection Linear layers.")
    return replaced


class PretrainedClassifier(nn.Module):
    """Unified wrapper for ImageNet CNNs and HuggingFace ViT foundation encoders."""

    SUPPORTED_CNNS = ("resnet18", "densenet121", "convnext_tiny")
    SUPPORTED_VITS = {
        "rad_dino": "microsoft/rad-dino",
        "dinov2_base": "facebook/dinov2-base",
    }

    def __init__(
        self,
        arch: str,
        num_classes: int = 3,
        freeze_backbone: bool = False,
        use_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.freeze_backbone_flag = freeze_backbone
        self.use_lora = use_lora
        self.is_vit = arch in self.SUPPORTED_VITS

        if arch == "resnet18":
            net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
        elif arch == "densenet121":
            net = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
            feat_dim = net.classifier.in_features
            net.classifier = nn.Identity()
            self.backbone = net
        elif arch == "convnext_tiny":
            net = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            feat_dim = net.classifier[2].in_features
            net.classifier = nn.Sequential(net.classifier[0], net.classifier[1])
            self.backbone = net
        elif arch in self.SUPPORTED_VITS:
            from transformers import AutoModel

            hf_id = self.SUPPORTED_VITS[arch]
            self.backbone = AutoModel.from_pretrained(hf_id)
            feat_dim = int(self.backbone.config.hidden_size)
        else:
            raise ValueError(f"Unsupported pretrained architecture: {arch!r}")

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, num_classes),
        )

        if use_lora:
            if not self.is_vit:
                raise ValueError("LoRA is currently configured for ViT encoders (rad_dino / dinov2_base).")
            _inject_vit_lora(self.backbone, rank=lora_rank, alpha=lora_alpha)
        elif freeze_backbone:
            self.set_backbone_frozen(True)

    def set_backbone_frozen(self, frozen: bool) -> None:
        self.freeze_backbone_flag = frozen
        for p in self.backbone.parameters():
            p.requires_grad = not frozen
        if frozen:
            self._freeze_bn_eval()

    def _freeze_bn_eval(self) -> None:
        for m in self.backbone.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()

    def train(self, mode: bool = True) -> "PretrainedClassifier":
        super().train(mode)
        if mode and (self.freeze_backbone_flag or self.use_lora):
            self._freeze_bn_eval()
        return self

    def backbone_trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def head_trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.head.parameters() if p.requires_grad]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_vit:
            out = self.backbone(pixel_values=x)
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                return out.pooler_output
            return out.last_hidden_state[:, 0]
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.head(feats)


def build_model(
    arch: str,
    num_classes: int = 3,
    in_channels: int = 1,
    freeze_backbone: bool = False,
    use_lora: bool = False,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    dropout: float = 0.1,
) -> nn.Module:
    if arch == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes, in_channels=in_channels)
    return PretrainedClassifier(
        arch=arch,
        num_classes=num_classes,
        freeze_backbone=freeze_backbone,
        use_lora=use_lora,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        dropout=dropout,
    )


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the spatial feature layer used for Grad-CAM on each CNN architecture."""
    if arch == "baseline_cnn":
        # Last Conv2d in BaselineCNN.features (index 6)
        return model.features[6]
    if arch == "resnet18":
        return model.backbone.layer4[-1]
    if arch == "densenet121":
        return model.backbone.features.denseblock4
    if arch == "convnext_tiny":
        return model.backbone.features[-1][-1]
    raise ValueError(f"Grad-CAM spatial layer not defined for arch={arch!r}")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)
