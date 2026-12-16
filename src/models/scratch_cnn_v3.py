"""
Scratch CNN V3: a ResNet-style encoder designed for training from scratch
on a small fine-grained dataset (CUB-200-2011, ~27 training images per class).

Design choices (each one is a known fix for the problems seen in V1/V2):

* ResNet-C stem (three 3x3 convs instead of one 7x7) + max-pool:
  cheaper than V2's stride-1 stem at 224x224 and a better first layer
  (He et al., "Bag of Tricks for Image Classification", 2019).
* Four stages of BasicBlocks, widths 64-128-256-512, depths 2-2-2-2:
  ResNet-18 capacity (~11M params) instead of V2's 1.3M.
* ResNet-D shortcut (avg-pool, then 1x1 conv) when downsampling, so the
  shortcut no longer discards 3/4 of the activations (Bag of Tricks).
* Squeeze-and-Excitation channel attention in every block
  (Hu et al., 2018): cheap and useful for fine-grained cues such as the
  colour of a wing bar.
* Zero-initialised last BatchNorm in each residual branch, so every block
  starts as an identity and the deep network trains like a shallow one
  early on (Goyal et al., 2017).
* Stochastic depth (Huang et al., 2016) as a regulariser.
* Configurable activation (ReLU / SiLU / GELU ...). Differences between
  modern activations are small (about 1-2%, see docs).

At 224x224 the encoder returns [B, 512, 7, 7], the same shape as the
team's ResNet18Encoder, so every Phase 2 decoder can swap the two
encoders without code changes. ``forward_pyramid`` also returns the
intermediate stage outputs for U-Net skip connections (colorization).
"""

from typing import List, Sequence

import torch
from torch import nn

from .encoder import BaseEncoder


ACTIVATIONS = {
    "relu": nn.ReLU,
    "silu": nn.SiLU,  # a.k.a. Swish
    "gelu": nn.GELU,
    "leaky_relu": nn.LeakyReLU,
    "elu": nn.ELU,
}


def make_activation(name: str) -> nn.Module:
    if name not in ACTIVATIONS:
        raise ValueError(
            f"Unknown activation '{name}'. Choose one of {sorted(ACTIVATIONS)}."
        )
    activation = ACTIVATIONS[name]
    # GELU has no inplace argument
    return activation() if name == "gelu" else activation(inplace=True)


class DropPath(nn.Module):
    """Stochastic depth: drop the whole residual branch per sample."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0], 1, 1, 1)).bernoulli_(keep)
        return x * mask / keep


class SqueezeExcitation(nn.Module):
    """Channel attention: re-weight channels from their global average."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.gate(self.fc2(self.act(self.fc1(self.pool(x)))))
        return x * scale


class BasicBlock(nn.Module):
    """Two 3x3 convolutions with an (optional) SE module and a shortcut."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        activation: str = "relu",
        use_se: bool = True,
        drop_path: float = 0.0,
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = make_activation(activation)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        # Zero-init: the residual branch starts at 0, the block at identity
        nn.init.zeros_(self.bn2.weight)

        self.se = SqueezeExcitation(out_channels) if use_se else nn.Identity()
        self.drop_path = DropPath(drop_path)

        if stride != 1 or in_channels != out_channels:
            # ResNet-D: average-pool first so no activation is skipped
            pool = (
                nn.AvgPool2d(kernel_size=stride, stride=stride, ceil_mode=True)
                if stride != 1 else nn.Identity()
            )
            self.shortcut = nn.Sequential(
                pool,
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.act2 = make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)

        return self.act2(self.drop_path(out) + identity)


class ScratchCNNEncoderV3(BaseEncoder):
    """
    SE-ResNet-18-D style encoder trained entirely from scratch.

    Input:            [B, 3, 224, 224]
    Spatial features: [B, 512, 7, 7]   (forward_features)
    Pooled features:  [B, 512]         (forward)
    Pyramid:          [B,64,56,56], [B,128,28,28], [B,256,14,14], [B,512,7,7]
    """

    def __init__(
        self,
        widths: Sequence[int] = (64, 128, 256, 512),
        depths: Sequence[int] = (2, 2, 2, 2),
        activation: str = "relu",
        use_se: bool = True,
        drop_path_rate: float = 0.05,
        stem_width: int = 32,
    ):
        super().__init__()

        if len(widths) != len(depths):
            raise ValueError("widths and depths must have the same length.")

        self._out_dim = int(widths[-1])

        # ResNet-C stem: 224 -> 112 (stride-2 conv) -> 56 (max-pool)
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_width, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            make_activation(activation),
            nn.Conv2d(stem_width, stem_width, 3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            make_activation(activation),
            nn.Conv2d(stem_width, widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            make_activation(activation),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # Stochastic depth grows linearly with block index
        total_blocks = sum(depths)
        block_index = 0

        stages = []
        in_channels = widths[0]

        for stage_index, (width, depth) in enumerate(zip(widths, depths)):
            blocks = []
            for i in range(depth):
                stride = 2 if (i == 0 and stage_index > 0) else 1
                rate = drop_path_rate * block_index / max(1, total_blocks - 1)
                blocks.append(
                    BasicBlock(
                        in_channels, width, stride=stride,
                        activation=activation, use_se=use_se,
                        drop_path=rate,
                    )
                )
                in_channels = width
                block_index += 1
            stages.append(nn.Sequential(*blocks))

        self.stages = nn.ModuleList(stages)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                # Keep the zero-init of each block's last BN
                if module.weight.abs().sum() != 0:
                    nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @property
    def out_dim(self) -> int:
        return self._out_dim

    @property
    def gradcam_layer(self) -> nn.Module:
        # Second conv of the last block: highest-level spatial features
        return self.stages[-1][-1].conv2

    def forward_pyramid(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return every stage's output, from highest resolution to lowest."""
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return x
