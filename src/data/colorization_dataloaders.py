"""Reproducible dataloaders for image colorization."""

import torch

from torch.utils.data import DataLoader

from src.data.splitting import load_partitions
from src.data.dataloaders import seed_worker
from src.data.colorization_dataset import ColorizationDataset


def create_colorization_datasets(
    image_size: int = 256,
    split_path=None,
    config_path=None,
    partitions=None,
    train_augmentation: bool = True,
):

    if partitions is None:
        partitions = load_partitions(
            split_path,
            config_path,
        )

    train_dataset = ColorizationDataset(
        partitions["train"],
        image_size=image_size,
        is_training=train_augmentation,
    )

    val_dataset = ColorizationDataset(
        partitions["val"],
        image_size=image_size,
        is_training=False,
    )

    test_dataset = ColorizationDataset(
        partitions["test"],
        image_size=image_size,
        is_training=False,
    )

    return train_dataset, val_dataset, test_dataset


def create_colorization_dataloaders(
    image_size: int = 256,
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
    split_path=None,
    config_path=None,
    partitions=None,
    train_augmentation: bool = True,
    pin_memory: bool = False,
    persistent_workers: bool = False,
):

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    datasets = create_colorization_datasets(
        image_size=image_size,
        split_path=split_path,
        config_path=config_path,
        partitions=partitions,
        train_augmentation=train_augmentation,
    )

    def make_loader(dataset, shuffle):

        generator = torch.Generator()
        generator.manual_seed(seed)

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            generator=generator,
            pin_memory=pin_memory,
            persistent_workers=(
                persistent_workers and num_workers > 0
            ),
            drop_last=False,
        )

    train_loader = make_loader(datasets[0], True)
    val_loader = make_loader(datasets[1], False)
    test_loader = make_loader(datasets[2], False)

    return train_loader, val_loader, test_loader