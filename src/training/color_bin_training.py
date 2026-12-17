"""Training and evaluation engine for color-bin colorization."""

import math

import torch

from tqdm import tqdm

from src.data.color_bins import (
    prepare_color_bin_targets,
)

from src.data.color_space import (
    normalized_lab_to_rgb,
)

from src.evaluation.colorization_metrics import (
    ColorizationMetricTracker,
)


@torch.no_grad()
def compute_bin_accuracy(logits, target_indices):
    """Compare predictions with the nearest target color bin."""

    nearest_target = target_indices[:, 0]

    top1 = logits.argmax(dim=1)

    top5 = logits.topk(
        k=5,
        dim=1,
    ).indices

    correct_top1 = (
        top1 == nearest_target
    ).sum().item()

    correct_top5 = (
        top5 == nearest_target.unsqueeze(1)
    ).any(dim=1).sum().item()

    total = nearest_target.numel()

    return correct_top1, correct_top5, total


def run_color_bin_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    mixed_precision=False,
    gradient_clip=1.0,
    temperature=0.38,
    max_batches=None,
    compute_metrics=True,
):
    """Run one training or validation epoch."""

    training = optimizer is not None

    device = torch.device(device)

    use_amp = (
        mixed_precision
        and device.type == "cuda"
    )

    model.train(training)
    criterion.train(training)

    totals = {
        "loss_total": 0.0,
        "loss_ce": 0.0,
        "loss_weighted_ce": 0.0,
        "mean_pixel_weight": 0.0,
    }

    metric_tracker = ColorizationMetricTracker()

    total_samples = 0

    correct_top1 = 0
    correct_top5 = 0
    total_pixels = 0

    progress = tqdm(
        loader,
        desc="Training" if training else "Validation",
        leave=False,
    )

    for batch_index, batch in enumerate(progress):

        if (
            max_batches is not None
            and batch_index >= max_batches
        ):
            break

        encoder_input = batch["encoder_input"].to(
            device,
            non_blocking=True,
        )

        target_ab = batch["ab"].to(
            device,
            non_blocking=True,
        )

        l = batch["l"].to(
            device,
            non_blocking=True,
        )

        target_rgb = batch["rgb"].to(
            device,
            non_blocking=True,
        )

        batch_size = encoder_input.shape[0]

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            # Mixed precision is used only for model inference.
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                logits = model(encoder_input)

            # Target preparation and loss remain float32.
            indices, weights = prepare_color_bin_targets(
                target_ab,
                model.color_bins,
                output_size=logits.shape[-2:],
            )

            losses = criterion(
                logits,
                indices,
                weights,
            )

            loss = losses["total"]

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at batch {batch_index}"
                )

            if training:

                if scaler is not None and use_amp:

                    scaler.scale(loss).backward()

                    scaler.unscale_(optimizer)

                    if gradient_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            gradient_clip,
                        )

                    scaler.step(optimizer)
                    scaler.update()

                else:

                    loss.backward()

                    if gradient_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            gradient_clip,
                        )

                    optimizer.step()

        totals["loss_total"] += (
            losses["total"].item() * batch_size
        )

        totals["loss_ce"] += (
            losses["ce"].item() * batch_size
        )

        totals["loss_weighted_ce"] += (
            losses["weighted_ce"].item() * batch_size
        )

        totals["mean_pixel_weight"] += (
            losses["mean_pixel_weight"].item()
            * batch_size
        )

        total_samples += batch_size

        with torch.no_grad():

            c1, c5, pixels = compute_bin_accuracy(
                logits.detach(),
                indices,
            )

            correct_top1 += c1
            correct_top5 += c5
            total_pixels += pixels

            if compute_metrics:

                predicted_ab = model.color_bins.decode(
                    logits.detach(),
                    temperature=temperature,
                    output_size=l.shape[-2:],
                )

                predicted_rgb = normalized_lab_to_rgb(
                    l.float(),
                    predicted_ab.float(),
                )
                metric_tracker.update(
                    predicted_rgb,
                    target_rgb,
                )

                metric_tracker.update(
                    predicted_rgb,
                    target_rgb,
                )

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            top1=f"{100 * correct_top1 / total_pixels:.2f}%",
        )

    if total_samples == 0:
        raise RuntimeError("No samples were processed.")

    results = {
        key: value / total_samples
        for key, value in totals.items()
    }

    results["bin_top1_accuracy"] = (
        correct_top1 / total_pixels
    )

    results["bin_top5_accuracy"] = (
        correct_top5 / total_pixels
    )

    results["samples"] = total_samples

    if compute_metrics:
        results.update(metric_tracker.compute())

    for key, value in results.items():

        if not math.isfinite(float(value)):
            raise FloatingPointError(
                f"Non-finite epoch metric: {key}"
            )

    return results