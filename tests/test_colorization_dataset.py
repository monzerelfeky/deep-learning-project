import numpy as np
import torch

from PIL import Image

from src.data.color_space import normalized_lab_to_rgb

from src.data.colorization_dataset import (
    ColorizationDataset,
)

from src.data.colorization_dataloaders import (
    create_colorization_dataloaders,
)


def make_samples(count=8):

    rng = np.random.default_rng(42)

    return [
        {
            "image": Image.fromarray(
                rng.integers(
                    0, 256,
                    size=(100, 120, 3),
                    dtype=np.uint8,
                )
            ),
            "label": i % 200,
            "file_name": f"bird_{i}.jpg",
        }
        for i in range(count)
    ]


def test_dataset_length():

    dataset = ColorizationDataset(make_samples())

    assert len(dataset) == 8


def test_sample_shapes():

    dataset = ColorizationDataset(
        make_samples(),
        image_size=64,
    )

    sample = dataset[0]

    assert sample["l"].shape == (1, 64, 64)
    assert sample["ab"].shape == (2, 64, 64)
    assert sample["rgb"].shape == (3, 64, 64)
    assert sample["encoder_input"].shape == (3, 64, 64)


def test_sample_ranges():

    dataset = ColorizationDataset(
        make_samples(),
        image_size=64,
    )

    sample = dataset[0]

    assert sample["rgb"].min() >= 0
    assert sample["rgb"].max() <= 1

    assert sample["l"].min() >= -1e-5
    assert sample["l"].max() <= 1.00001

    assert sample["ab"].min() >= -1
    assert sample["ab"].max() <= 1


def test_metadata():

    dataset = ColorizationDataset(make_samples())

    sample = dataset[3]

    assert sample["label"] == 3
    assert sample["file_name"] == "bird_3.jpg"


def test_rgb_reconstruction():

    dataset = ColorizationDataset(
        make_samples(),
        image_size=64,
    )

    sample = dataset[0]

    reconstructed = normalized_lab_to_rgb(
        sample["l"],
        sample["ab"],
    )

    error = (
        reconstructed - sample["rgb"]
    ).abs().mean()

    assert error.item() < 1e-4


def test_training_alignment():

    dataset = ColorizationDataset(
        make_samples(),
        image_size=64,
        is_training=True,
    )

    for _ in range(5):

        sample = dataset[0]

        reconstructed = normalized_lab_to_rgb(
            sample["l"],
            sample["ab"],
        )

        error = (
            reconstructed - sample["rgb"]
        ).abs().mean()

        assert error.item() < 1e-4


def test_validation_deterministic():

    dataset = ColorizationDataset(
        make_samples(),
        image_size=64,
        is_training=False,
    )

    first = dataset[0]
    second = dataset[0]

    assert torch.equal(first["rgb"], second["rgb"])
    assert torch.equal(first["l"], second["l"])
    assert torch.equal(first["ab"], second["ab"])


def test_grayscale_source_image():

    samples = make_samples()

    samples[0]["image"] = (
        samples[0]["image"].convert("L")
    )

    dataset = ColorizationDataset(
        samples,
        image_size=64,
    )

    sample = dataset[0]

    assert sample["rgb"].shape == (3, 64, 64)
    assert sample["ab"].abs().mean() < 1e-3


def test_dataloader_batch():

    partitions = {
        "train": make_samples(8),
        "val": make_samples(4),
        "test": make_samples(4),
    }

    train_loader, val_loader, test_loader = (
        create_colorization_dataloaders(
            partitions=partitions,
            image_size=64,
            batch_size=4,
            num_workers=0,
        )
    )

    batch = next(iter(train_loader))

    assert batch["l"].shape == (4, 1, 64, 64)
    assert batch["ab"].shape == (4, 2, 64, 64)
    assert batch["rgb"].shape == (4, 3, 64, 64)

    assert batch["encoder_input"].shape == (
        4, 3, 64, 64
    )

    assert batch["label"].shape == (4,)
    assert len(batch["file_name"]) == 4

    assert len(train_loader.dataset) == 8
    assert len(val_loader.dataset) == 4
    assert len(test_loader.dataset) == 4