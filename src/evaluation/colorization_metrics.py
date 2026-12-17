"""Evaluation metrics for image colorization."""

import torch
import kornia


@torch.no_grad()
def compute_colorization_metrics(
    predicted_rgb,
    target_rgb,
):
    """
    Compute per-image metrics for RGB images in [0, 1].

    Input:
        [B, 3, H, W]

    Returns:
        Dictionary containing one value per image.
    """

    if predicted_rgb.shape != target_rgb.shape:
        raise ValueError(
            "Prediction and target shapes must match."
        )

    if (
        predicted_rgb.ndim != 4
        or predicted_rgb.shape[1] != 3
    ):
        raise ValueError(
            "Expected RGB tensors [B, 3, H, W]."
        )

    prediction = predicted_rgb.float().clamp(0, 1)
    target = target_rgb.float().clamp(0, 1)

    dimensions = (1, 2, 3)

    difference = prediction - target

    mae = difference.abs().mean(
        dim=dimensions
    )

    mse = difference.square().mean(
        dim=dimensions
    )

    psnr = -10.0 * torch.log10(
        mse.clamp_min(1e-10)
    )

    ssim_map = kornia.metrics.ssim(
        prediction,
        target,
        window_size=11,
        max_val=1.0,
    )

    ssim = ssim_map.mean(
        dim=dimensions
    )

    predicted_lab = kornia.color.rgb_to_lab(
        prediction
    )

    target_lab = kornia.color.rgb_to_lab(
        target
    )

    # CIE76 Delta E.
    delta_e = (
        predicted_lab - target_lab
    ).square().sum(dim=1).sqrt()

    delta_e = delta_e.mean(
        dim=(1, 2)
    )

    # Chroma magnitude in standard CIELAB units.
    predicted_chroma = torch.linalg.vector_norm(
        predicted_lab[:, 1:],
        dim=1,
    )

    target_chroma = torch.linalg.vector_norm(
        target_lab[:, 1:],
        dim=1,
    )

    chroma_mae = (
        predicted_chroma - target_chroma
    ).abs().mean(dim=(1, 2))

    mean_predicted_chroma = predicted_chroma.mean(
        dim=(1, 2)
    )

    mean_target_chroma = target_chroma.mean(
        dim=(1, 2)
    )

    chroma_ratio = (
        mean_predicted_chroma + 1.0
    ) / (
        mean_target_chroma + 1.0
    )

    chroma_ratio_error = (
        chroma_ratio - 1.0
    ).abs()

    return {
        "mae": mae,
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim,
        "delta_e": delta_e,
        "chroma_mae": chroma_mae,
        "chroma_ratio": chroma_ratio,
        "chroma_ratio_error": chroma_ratio_error,
        "predicted_chroma": mean_predicted_chroma,
        "target_chroma": mean_target_chroma,
    }


class ColorizationMetricTracker:
    """Accumulate metrics across an entire dataset."""

    def __init__(self):
        self.reset()

    def reset(self):

        self.count = 0

        self.totals = {
            "mae": 0.0,
            "mse": 0.0,
            "psnr": 0.0,
            "ssim": 0.0,
            "delta_e": 0.0,
            "chroma_mae": 0.0,
            "chroma_ratio": 0.0,
            "chroma_ratio_error": 0.0,
            "predicted_chroma": 0.0,
            "target_chroma": 0.0,
        }

    def update(
        self,
        predicted_rgb,
        target_rgb,
    ):

        metrics = compute_colorization_metrics(
            predicted_rgb,
            target_rgb,
        )

        self.count += predicted_rgb.shape[0]

        for name, values in metrics.items():

            self.totals[name] += (
                values.sum().item()
            )

    def compute(self):

        if self.count == 0:
            raise RuntimeError(
                "No images have been evaluated."
            )

        return {
            name: total / self.count
            for name, total in self.totals.items()
        }