"""Color-space conversion utilities for image colorization."""

import torch
import kornia.color as color


L_SCALE = 100.0
AB_SCALE = 128.0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def rgb_to_normalized_lab(
    rgb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert RGB images in [0, 1] into normalized LAB channels.

    Supports:
        [3, H, W]
        [B, 3, H, W]

    Returns:
        L:  [0, 1]
        AB: approximately [-1, 1]
    """
    lab = color.rgb_to_lab(rgb)

    l = lab[..., :1, :, :] / L_SCALE
    ab = lab[..., 1:, :, :] / AB_SCALE

    return l, ab


def normalized_lab_to_rgb(
    l: torch.Tensor,
    ab: torch.Tensor,
) -> torch.Tensor:
    """
    Reconstruct RGB images from normalized LAB channels.

    Returns RGB values in [0, 1].
    """
    lab = torch.cat(
        [
            l * L_SCALE,
            ab * AB_SCALE,
        ],
        dim=-3,
    )

    return color.lab_to_rgb(lab, clip=True)


def prepare_encoder_input(
    l: torch.Tensor,
) -> torch.Tensor:
    """
    Convert normalized lightness into a three-channel
    grayscale image and apply ImageNet normalization.
    """
    if l.ndim not in (3, 4) or l.shape[-3] != 1:
        raise ValueError(
            "Expected [1, H, W] or [B, 1, H, W]."
        )

    # Convert LAB lightness to neutral grayscale RGB.
    grayscale = normalized_lab_to_rgb(
        l,
        torch.zeros_like(l).repeat_interleave(2, dim=-3),
    )

    mean = grayscale.new_tensor(IMAGENET_MEAN)
    std = grayscale.new_tensor(IMAGENET_STD)

    if grayscale.ndim == 4:
        mean = mean.view(1, 3, 1, 1)
        std = std.view(1, 3, 1, 1)
    else:
        mean = mean.view(3, 1, 1)
        std = std.view(3, 1, 1)

    return (grayscale - mean) / std