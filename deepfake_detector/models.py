"""Model zoo.

Three models, from simplest to the project's proposed method:

1. simple_cnn       - small CNN trained from scratch. Fast on CPU; good for demos.
2. efficientnet_b0  - ImageNet-pretrained EfficientNet-B0, fine-tuned. Strong baseline.
3. freq_fusion      - PROPOSED: EfficientNet-B0 (RGB/spatial branch) + a small CNN on
                      the image's Fourier spectrum (frequency branch), fused before the
                      classifier. GANs and diffusion models leave periodic upsampling
                      artifacts that are easy to see in the frequency domain but hard to
                      see in pixels, so the extra branch adds complementary evidence.

Every model outputs ONE logit per image: sigmoid(logit) = P(fake).
Every model exposes `gradcam_layer()` so Grad-CAM can explain its decisions.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
from torchvision import models as tvm

from .data import IMAGENET_MEAN, IMAGENET_STD


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


# --------------------------------------------------------------------------- #
# 1. Simple CNN
# --------------------------------------------------------------------------- #
class SimpleCNN(nn.Module):
    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3, 32), _conv_block(32, 64), _conv_block(64, 128), _conv_block(128, 256)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x))).squeeze(1)

    def gradcam_layer(self) -> nn.Module:
        return self.features[-1]


# --------------------------------------------------------------------------- #
# 2. EfficientNet-B0
# --------------------------------------------------------------------------- #
def _efficientnet_b0(pretrained: bool) -> nn.Module:
    if pretrained:
        try:
            return tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        except Exception as exc:  # no internet, firewall, etc.
            warnings.warn(
                f"Could not download ImageNet weights ({exc.__class__.__name__}: {exc}). "
                "Falling back to random initialisation - accuracy will be lower. "
                "Check your internet connection or pass --no-pretrained to silence this.",
                stacklevel=2,
            )
    return tvm.efficientnet_b0(weights=None)


class EfficientNetDetector(nn.Module):
    feature_dim = 1280

    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        backbone = _efficientnet_b0(pretrained)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(self.feature_dim, 1))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.pool(self.features(x)), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x)).squeeze(1)

    def gradcam_layer(self) -> nn.Module:
        return self.features[-1]


# --------------------------------------------------------------------------- #
# 3. Frequency-fusion (proposed)
# --------------------------------------------------------------------------- #
def log_spectrum(x: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalised RGB batch (B,3,H,W) -> standardised log-magnitude
    Fourier spectrum (B,1,H,W), low frequencies in the centre."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    rgb = x * std + mean
    gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    spec = torch.fft.fftshift(torch.fft.fft2(gray.float()), dim=(-2, -1))
    mag = torch.log(spec.abs() + 1e-6)
    mu = mag.mean(dim=(-2, -1), keepdim=True)
    sd = mag.std(dim=(-2, -1), keepdim=True) + 1e-6
    return ((mag - mu) / sd).unsqueeze(1).to(x.dtype)


class FrequencyBranch(nn.Module):
    out_dim = 128

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            _conv_block(1, 16), _conv_block(16, 32), _conv_block(32, 64), _conv_block(64, 128),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(log_spectrum(x))


class FreqFusionDetector(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.rgb = EfficientNetDetector(pretrained=pretrained)
        self.rgb.head = nn.Identity()  # we only need its embedding
        self.freq = FrequencyBranch()
        fused = EfficientNetDetector.feature_dim + FrequencyBranch.out_dim
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(fused, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.rgb.embed(x), self.freq(x)], dim=1)
        return self.head(z).squeeze(1)

    def gradcam_layer(self) -> nn.Module:
        return self.rgb.features[-1]


# --------------------------------------------------------------------------- #
MODEL_NAMES = ["simple_cnn", "efficientnet_b0", "freq_fusion"]


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    if name == "simple_cnn":
        return SimpleCNN()
    if name == "efficientnet_b0":
        return EfficientNetDetector(pretrained=pretrained)
    if name == "freq_fusion":
        return FreqFusionDetector(pretrained=pretrained)
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
