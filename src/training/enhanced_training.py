import torch

from tqdm import tqdm
from torchvision.transforms import v2


def train_one_epoch_enhanced(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    scaler,
    max_batches=None,
    batch_augmentation=None,
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    use_amp = device.type == "cuda"

    for batch_idx, (images, labels) in enumerate(
        tqdm(train_loader, desc="Training")
    ):

        if (
            max_batches is not None
            and batch_idx >= max_batches
        ):
            break

        images = images.to(
            device,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        if batch_augmentation is not None:
            images, labels = batch_augmentation(images, labels)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):

            logits = model(images)

            loss = criterion(logits, labels)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        scaler.step(optimizer)

        scaler.update()

        count = labels.size(0)

        running_loss += loss.item() * count

        predictions = logits.argmax(dim=1)
        if labels.ndim == 2:
            correct += labels.gather(1, predictions[:, None]).sum().item()
        else:
            correct += (predictions == labels).sum().item()

        total += count

    if total == 0:
        raise RuntimeError("No training samples processed")

    return (
        running_loss / total,
        correct / total,
    )