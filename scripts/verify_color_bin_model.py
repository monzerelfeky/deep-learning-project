import torch

from src.models.colorization_bins import (
    ResNet18ColorBinUNet,
)

from src.data.color_bins import (
    prepare_color_bin_targets,
)

from src.training.color_bin_losses import (
    ColorBinLoss,
)


CHECKPOINT = (
    "checkpoints/resnet18/"
    "resnet18_enhanced_strong_regularization/"
    "best_model.pt"
)


def main():

    torch.manual_seed(42)

    model = ResNet18ColorBinUNet(
        checkpoint_path=CHECKPOINT,
        freeze_encoder=True,
    )

    model.train()

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    encoder_params = sum(
        p.numel()
        for p in model.encoder.parameters()
    )

    print("Model loaded successfully")

    print(f"Total parameters: {total_params:,}")

    print(f"Encoder parameters: {encoder_params:,}")

    print(f"Trainable parameters: {trainable_params:,}")

    x = torch.randn(2, 3, 256, 256)

    ab = torch.rand(2, 2, 256, 256) - 0.5

    logits = model(x)

    print("Logits shape:", logits.shape)

    indices, weights = prepare_color_bin_targets(
        ab,
        model.color_bins,
        output_size=logits.shape[-2:],
    )

    print("Target indices:", indices.shape)

    print("Target weights:", weights.shape)

    criterion = ColorBinLoss()

    losses = criterion(
        logits,
        indices,
        weights,
    )

    print("Cross-entropy:", losses["ce"].item())

    losses["total"].backward()

    print(
        "Decoder gradient:",
        model.head.weight.grad.norm().item(),
    )

    print(
        "Encoder gradients:",
        any(
            p.grad is not None
            for p in model.encoder.parameters()
        ),
    )

    model.eval()

    with torch.no_grad():

        l = torch.rand(2, 1, 256, 256)

        rgb = model.colorize(l)

    print("RGB output shape:", rgb.shape)

    print(
        "RGB output range:",
        rgb.min().item(),
        rgb.max().item(),
    )

    print("Verification completed successfully.")


if __name__ == "__main__":
    main()