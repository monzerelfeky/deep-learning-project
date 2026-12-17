"""ResNet18 U-Net for probabilistic LAB colorization."""

import torch
from torch import nn

from src.models.colorization import (
    DecoderBlock,
    load_classification_encoder,
)

from src.data.color_bins import LABColorBins

from src.data.color_space import (
    prepare_encoder_input,
    normalized_lab_to_rgb,
)


class ResNet18ColorBinUNet(nn.Module):
    """Predict a distribution over 313 LAB color bins."""

    def __init__(
        self,
        encoder=None,
        checkpoint_path=None,
        freeze_encoder=True,
        bins_path=None,
    ):
        super().__init__()

        if encoder is not None and checkpoint_path is not None:
            raise ValueError(
                "Provide an encoder or checkpoint, not both."
            )

        if encoder is None:

            if checkpoint_path is None:
                raise ValueError(
                    "A trained encoder checkpoint is required."
                )

            encoder = load_classification_encoder(
                checkpoint_path,
                freeze_encoder=freeze_encoder,
            )

        self.encoder = encoder

        self.encoder.freeze_bn_stats = True

        self.encoder.set_frozen(freeze_encoder)

        if bins_path is None:
            self.color_bins = LABColorBins()
        else:
            self.color_bins = LABColorBins(
                bins_path=bins_path
            )

        self.decoder1 = DecoderBlock(
            in_channels=512,
            skip_channels=256,
            out_channels=256,
        )

        self.decoder2 = DecoderBlock(
            in_channels=256,
            skip_channels=128,
            out_channels=128,
        )

        self.decoder3 = DecoderBlock(
            in_channels=128,
            skip_channels=64,
            out_channels=64,
        )

        self.head = nn.Conv2d(
            in_channels=64,
            out_channels=self.color_bins.num_bins,
            kernel_size=1,
        )

        self.initialize_decoder()

    def initialize_decoder(self):
        """Initialize decoder without changing encoder weights."""

        for block in [
            self.decoder1,
            self.decoder2,
            self.decoder3,
        ]:

            for module in block.modules():

                if isinstance(module, nn.Conv2d):

                    nn.init.kaiming_normal_(
                        module.weight,
                        mode="fan_out",
                        nonlinearity="relu",
                    )

                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        nn.init.normal_(
            self.head.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.zeros_(self.head.bias)

    def set_encoder_stage(self, stage):
        """Support progressive encoder unfreezing."""

        self.encoder.set_trainable_stage(stage)

        self.encoder.train(self.training)

    def extract_features(self, x):
        """Extract spatial ResNet18 features."""

        backbone = self.encoder.backbone

        x = backbone[0](x)
        x = backbone[1](x)
        x = backbone[2](x)
        x = backbone[3](x)

        skip1 = backbone[4](x)
        skip2 = backbone[5](skip1)
        skip3 = backbone[6](skip2)

        bottleneck = backbone[7](skip3)

        return bottleneck, skip1, skip2, skip3

    def forward(self, encoder_input):
        """
        Input:
            [B, 3, H, W]

        Output:
            [B, 313, approximately H/4, W/4]
        """

        if (
            encoder_input.ndim != 4
            or encoder_input.shape[1] != 3
        ):
            raise ValueError(
                "Expected encoder input [B, 3, H, W]."
            )

        bottleneck, s1, s2, s3 = (
            self.extract_features(encoder_input)
        )

        x = self.decoder1(bottleneck, s3)

        x = self.decoder2(x, s2)

        x = self.decoder3(x, s1)

        logits = self.head(x)

        return logits

    def predict_ab(
        self,
        encoder_input,
        temperature=0.38,
    ):
        """Decode predicted color probabilities into AB."""

        logits = self.forward(encoder_input)

        return self.color_bins.decode(
            logits,
            temperature=temperature,
            output_size=encoder_input.shape[-2:],
        )

    def colorize(
        self,
        l,
        temperature=0.38,
    ):
        """Generate RGB images from normalized LAB lightness."""

        encoder_input = prepare_encoder_input(l)

        predicted_ab = self.predict_ab(
            encoder_input,
            temperature=temperature,
        )

        return normalized_lab_to_rgb(
            l.float(),
            predicted_ab.float(),
        )