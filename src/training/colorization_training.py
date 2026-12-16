"""Training and evaluation engine for LAB image colorization."""

from contextlib import nullcontext

import torch

from tqdm.auto import tqdm

from src.data.color_space import normalized_lab_to_rgb

from src.evaluation.colorization_metrics import (
    ColorizationMetricTracker,
)


def get_encoder_stage(epoch, mode, stages):

    if mode == "frozen":
        return 0

    if mode == "finetune":
        return 3

    if mode != "progressive":
        raise ValueError(f"Unknown training mode: {mode}")

    stage = 0

    for start_epoch, value in sorted(
        stages.items(),
        key=lambda item: int(item[0]),
    ):
        if epoch >= int(start_epoch):
            stage = int(value)

    return stage


def create_optimizer(
    model,
    decoder_lr,
    encoder_lr,
    weight_decay,
):

    encoder_parameters = list(
        model.encoder.parameters()
    )

    encoder_ids = {
        id(p) for p in encoder_parameters
    }

    decoder_parameters = [
        p for p in model.parameters()
        if id(p) not in encoder_ids
    ]

    # Include frozen parameters so they can be
    # unfrozen later without rebuilding the optimizer.
    return torch.optim.AdamW(
        [
            {
                "params": encoder_parameters,
                "lr": encoder_lr,
                "name": "encoder",
            },
            {
                "params": decoder_parameters,
                "lr": decoder_lr,
                "name": "decoder",
            },
        ],
        weight_decay=weight_decay,
    )


def move_batch(batch, device):

    return {
        key: (
            value.to(device, non_blocking=True)
            if isinstance(value, torch.Tensor)
            else value
        )
        for key, value in batch.items()
    }


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    mixed_precision=False,
    gradient_clip=1.0,
    max_batches=None,
    compute_metrics=True,
):

    training = optimizer is not None

    model.train(training)
    criterion.train(training)

    use_amp = (
        mixed_precision
        and device.type == "cuda"
    )

    tracker = ColorizationMetricTracker()

    loss_totals = {
        "total": 0.0,
        "l1": 0.0,
        "chroma_l1": 0.0,
        "perceptual": 0.0,
        "ssim": 0.0,
    }

    count = 0

    total_batches = len(loader)

    if max_batches is not None:
        total_batches = min(
            total_batches,
            max_batches,
        )

    progress = tqdm(
        loader,
        total=total_batches,
        desc="Train" if training else "Validation",
        leave=False,
    )

    context = (
        nullcontext()
        if training
        else torch.no_grad()
    )

    with context:

        for index, batch in enumerate(progress):

            if (
                max_batches is not None
                and index >= max_batches
            ):
                break

            batch = move_batch(batch, device)

            batch_size = batch["l"].shape[0]

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                enabled=use_amp,
                dtype=torch.float16,
            ):
                predicted_ab = model(
                    batch["encoder_input"]
                )

            # LAB conversion and loss computation
            # remain in float32 for numerical stability.
            losses = criterion(
                predicted_ab.float(),
                batch["ab"],
                batch["l"],
                batch["rgb"],
            )

            loss = losses["total"]

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at batch {index}"
                )

            if training:

                if scaler is not None and scaler.is_enabled():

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

            count += batch_size

            for name in loss_totals:

                loss_totals[name] += (
                    losses[name].detach().item()
                    * batch_size
                )

            if compute_metrics:

                with torch.no_grad():

                    predicted_rgb = normalized_lab_to_rgb(
                        batch["l"].float(),
                        predicted_ab.detach().float(),
                    )

                    tracker.update(
                        predicted_rgb,
                        batch["rgb"],
                    )

            progress.set_postfix(
                loss=f"{loss_totals['total'] / count:.4f}"
            )

    if count == 0:
        raise RuntimeError("No batches processed.")

    results = {
        f"loss_{name}": value / count
        for name, value in loss_totals.items()
    }

    if compute_metrics:
        results.update(tracker.compute())

    return results


@torch.no_grad()
def evaluate_grayscale_baseline(
    loader,
    device,
    max_batches=None,
):

    tracker = ColorizationMetricTracker()

    for index, batch in enumerate(
        tqdm(loader, desc="Grayscale baseline")
    ):

        if (
            max_batches is not None
            and index >= max_batches
        ):
            break

        batch = move_batch(batch, device)

        grayscale_rgb = normalized_lab_to_rgb(
            batch["l"],
            torch.zeros_like(batch["ab"]),
        )

        tracker.update(
            grayscale_rgb,
            batch["rgb"],
        )

    return tracker.compute()