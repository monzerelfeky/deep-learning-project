"""ResNet18 U-Net for LAB image colorization."""

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from src.models.transfer import ResNet18Encoder
from src.models.classifier import BirdClassifier

from src.data.color_space import (
    prepare_encoder_input,
    normalized_lab_to_rgb,
)


class ConvBlock(nn.Module):
    """Two convolution layers with normalization."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    """Upsampling followed by optional skip connection."""

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
    ):
        super().__init__()

        self.skip_channels = skip_channels

        self.conv = ConvBlock(
            in_channels + skip_channels,
            out_channels,
        )

    def forward(self, x, skip=None, output_size=None):

        if skip is not None:

            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            x = torch.cat([x, skip], dim=1)

        else:

            if self.skip_channels != 0:
                raise ValueError(
                    "Expected a skip connection."
                )

            x = F.interpolate(
                x,
                size=output_size,
                scale_factor=(
                    2 if output_size is None else None
                ),
                mode="bilinear",
                align_corners=False,
            )

        return self.conv(x)


def load_classification_encoder(
    checkpoint_path,
    freeze_encoder=True,
):
    """Load the trained CUB classification encoder."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    encoder = ResNet18Encoder(
        pretrained=False,
        freeze_backbone=False,
    )

    classifier = BirdClassifier(
        encoder=encoder,
        num_classes=200,
        dropout=0.4,
    )

    classifier.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    encoder.set_frozen(freeze_encoder)

    # Preserve pretrained BatchNorm statistics.
    encoder.freeze_bn_stats = True

    encoder.eval()

    return encoder


class ResNet18UNet(nn.Module):
    """Predict normalized LAB AB channels from grayscale."""

    def __init__(
        self,
        encoder=None,
        checkpoint_path=None,
        freeze_encoder=True,
    ):
        super().__init__()

        if encoder is not None and checkpoint_path is not None:
            raise ValueError(
                "Provide an encoder or checkpoint, not both."
            )

        if encoder is None:

            if checkpoint_path is None:
                raise ValueError(
                    "A trained checkpoint is required."
                )

            encoder = load_classification_encoder(
                checkpoint_path,
                freeze_encoder=freeze_encoder,
            )

        self.encoder = encoder

        self.encoder.freeze_bn_stats = True
        self.encoder.set_frozen(freeze_encoder)

        self.decoder1 = DecoderBlock(
            512, 256, 256
        )

        self.decoder2 = DecoderBlock(
            256, 128, 128
        )

        self.decoder3 = DecoderBlock(
            128, 64, 64
        )

        self.decoder4 = DecoderBlock(
            64, 64, 32
        )

        self.decoder5 = DecoderBlock(
            32, 0, 16
        )

        self.output_head = nn.Sequential(
            nn.Conv2d(
                16,
                2,
                kernel_size=1,
            ),
            nn.Tanh(),
        )

        self._initialize_decoder()

    def _initialize_decoder(self):

        modules = [
            self.decoder1,
            self.decoder2,
            self.decoder3,
            self.decoder4,
            self.decoder5,
            self.output_head,
        ]

        for block in modules:

            for module in block.modules():

                if isinstance(module, nn.Conv2d):

                    nn.init.kaiming_normal_(
                        module.weight,
                        mode="fan_in",
                        nonlinearity="relu",
                    )

                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        # Start with near-neutral color predictions.
        nn.init.normal_(
            self.output_head[0].weight,
            mean=0.0,
            std=0.01,
        )

    def set_encoder_stage(self, stage):
        """
        Stage 0: frozen
        Stage 1: unfreeze layer4
        Stage 2: unfreeze layer3 and layer4
        Stage 3: unfreeze entire encoder
        """

        self.encoder.set_trainable_stage(stage)

        self.encoder.train(self.training)

    def extract_features(self, x):

        backbone = self.encoder.backbone

        x = backbone[0](x)
        x = backbone[1](x)

        s1 = backbone[2](x)

        x = backbone[3](s1)

        s2 = backbone[4](x)
        s3 = backbone[5](s2)
        s4 = backbone[6](s3)

        bottleneck = backbone[7](s4)

        return s1, s2, s3, s4, bottleneck

    def forward(self, encoder_input):
        """
        Input:
            [B, 3, H, W]

        Output:
            [B, 2, H, W]
        """

        if (
            encoder_input.ndim != 4
            or encoder_input.shape[1] != 3
        ):
            raise ValueError(
                "Expected input [B, 3, H, W]."
            )

        output_size = encoder_input.shape[-2:]

        s1, s2, s3, s4, x = (
            self.extract_features(encoder_input)
        )

        x = self.decoder1(x, s4)
        x = self.decoder2(x, s3)
        x = self.decoder3(x, s2)
        x = self.decoder4(x, s1)

        x = self.decoder5(
            x,
            output_size=output_size,
        )

        return self.output_head(x)

    def colorize(self, l):
        """
        Convert normalized LAB lightness directly
        into a predicted RGB image.
        """

        encoder_input = prepare_encoder_input(l)

        predicted_ab = self(encoder_input)

        return normalized_lab_to_rgb(
            l.float(),
            predicted_ab.float(),
        )