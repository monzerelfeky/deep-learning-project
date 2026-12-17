"""Geometric preprocessing for image colorization."""

from torchvision import transforms
from torchvision.transforms import InterpolationMode


def get_colorization_transforms(
    image_size: int = 256,
    is_training: bool = False,
):
    """Transform RGB images before creating LAB pairs."""

    if image_size <= 0:
        raise ValueError("image_size must be positive.")

    if is_training:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(0.8, 1.0),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(
                degrees=10,
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
        ])

    return transforms.Compose([
        transforms.Resize(
            image_size,
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        ),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ])