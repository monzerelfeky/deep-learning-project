import math

from torchvision import transforms
from torchvision.transforms import InterpolationMode


# ImageNet normalization (ResNet18 was pretrained with it)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# CNN normalization: CUB statistics of the training partition
# (outputs/eda/summary.json, images.normalization_train_partition)
CNN_MEAN = (0.4849, 0.4990, 0.4324)
CNN_STD = (0.2271, 0.2225, 0.2613)

NORMALIZATION = {
    "scratch_cnn": (CNN_MEAN, CNN_STD),
    "resnet18": (IMAGENET_MEAN, IMAGENET_STD),
}


class ToRGB:
    """
    Convert a PIL image to RGB (8 CUB images are single-channel).

    A class instead of a lambda so the transform can be pickled
    by DataLoader workers on Windows.
    """

    def __call__(self, image):
        return image.convert("RGB")

    def __repr__(self):
        return f"{self.__class__.__name__}()"


def get_normalization(model_type="scratch_cnn"):
    """
    Return (mean, std) used to normalize images for model_type.
    """

    if model_type not in NORMALIZATION:
        raise ValueError(
            f"Unsupported model_type: {model_type}. "
            "Choose 'scratch_cnn' or 'resnet18'."
        )

    return NORMALIZATION[model_type]


AUGMENTATION_POLICIES = ("basic", "strong", "bird_safe")


def get_transforms(
    model_type="scratch_cnn",
    image_size=224,
    is_training=False,
    random_erasing_p=0.0,
    augmentation="basic",
):
    """
    Create preprocessing and augmentation transforms.

    Parameters
    ----------
    model_type : str
        'scratch_cnn' or 'resnet18'.

    image_size : int
        Output image height and width.

    is_training : bool
        Whether to apply random training augmentation.

    augmentation : str
        Training policy. 'basic' is the EDA-validated policy used by
        every Phase 1 baseline. 'strong' is the from-scratch recipe:
        wider crop scales, TrivialAugmentWide and RandomErasing (to be
        combined with CutMix/Mixup in the training loop). 'bird_safe'
        is an experiment: the crop and erasing of 'strong', but only
        changes a real bird photo could have. Ignored when
        is_training is False.

    Returns
    -------
    torchvision.transforms.Compose
        Image transformation pipeline.
    """

    mean, std = get_normalization(model_type)

    if not isinstance(image_size, int) or image_size <= 0:
        raise ValueError("image_size must be a positive integer.")

    if augmentation not in AUGMENTATION_POLICIES:
        raise ValueError(
            f"Unsupported augmentation: {augmentation}. "
            f"Choose one of {AUGMENTATION_POLICIES}."
        )

    if is_training and augmentation == "strong":
        return _strong_training_transforms(image_size, mean, std)

    if is_training and augmentation == "bird_safe":
        if random_erasing_p > 0:
            raise ValueError(
                "'bird_safe' has its own random erasing; "
                "leave random_erasing_p at 0."
            )
        return _bird_safe_training_transforms(image_size, mean, std)

    # Convert all images to RGB
    transform_list = [ToRGB()]

    if is_training:

        # A lower scale bound of 0.6 keeps most of the bird:
        # only 0.22% of crops lose more than half of it
        transform_list.append(
            transforms.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(0.6, 1.0),
                interpolation=InterpolationMode.BILINEAR
            )
        )

        # Horizontal flipping
        transform_list.append(
            transforms.RandomHorizontalFlip(p=0.5)
        )

        # Small rotations
        transform_list.append(
            transforms.RandomRotation(
                degrees=15,
                interpolation=InterpolationMode.BILINEAR
            )
        )

        # No hue jitter: a hue shift can turn one species into another
        transform_list.append(
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.0
            )
        )

    else:

        # Deterministic preprocessing for validation/test.
        # Resizing the shorter side to the crop size keeps
        # more of the bird than Resize(256) + CenterCrop(224)
        transform_list.append(
            transforms.Resize(
                image_size,
                interpolation=InterpolationMode.BILINEAR
            )
        )

        transform_list.append(
            transforms.CenterCrop(image_size)
        )

    # Convert to tensor
    transform_list.append(
        transforms.ToTensor()
    )

    # Apply model-specific normalization
    transform_list.append(
        transforms.Normalize(
            mean=mean,
            std=std
        )
    )

    if is_training and random_erasing_p > 0:

        transform_list.append(
            transforms.RandomErasing(
                p=random_erasing_p,
                scale=(0.02, 0.12),
                ratio=(0.3, 3.3),
                value=0,
            )
        )

    return transforms.Compose(transform_list)


def _strong_training_transforms(image_size, mean, std):
    """
    Heavier augmentation for a CNN trained from scratch.

    A network without pretrained weights sees only ~27 images per
    class, so it needs much more regularisation than a fine-tuned one:

    * RandomResizedCrop(scale 0.4-1): the EDA crop simulation
      (docs/eda_findings.md, section 6) shows a 0.4 bound still keeps
      84% of the bird on average (only 4.1% of crops lose more than
      half), while giving far more zoom/position variety than 0.6.
    * TrivialAugmentWide (Mueller & Hutter, 2021): one random photometric
      or geometric op per image, no tuning needed. It has no hue op, but
      its color ops (mostly Equalize and Solarize) still clearly shift the
      colours of about 8% of images, and it can rotate by up to 135 degrees
      (docs/eda_findings.md, section 10).
    * RandomErasing (Zhong et al., 2020): hides a random patch so the
      network cannot rely on a single body part.
    """

    return transforms.Compose([
        ToRGB(),
        transforms.RandomResizedCrop(
            size=(image_size, image_size),
            scale=(0.4, 1.0),
            interpolation=InterpolationMode.BILINEAR
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.TrivialAugmentWide(
            interpolation=InterpolationMode.BILINEAR
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
        transforms.RandomErasing(
            p=0.25, scale=(0.02, 0.2), value=0
        ),
    ])


# A square turned by 15 degrees needs 11.3% more room on each side
BIRD_SAFE_ROTATION = 15
BIRD_SAFE_PADDING = 0.12


def _bird_safe_training_transforms(image_size, mean, std):
    """
    Heavy augmentation that respects the EDA rules for bird photos.

    It keeps the crop, flip and erasing of 'strong' and replaces
    TrivialAugmentWide, which can rotate a bird by up to 135 degrees or
    invert its bright colours (Solarize). Here instead:

    * half of the photos turn by up to 15 degrees, and mirrored edges
      fill the corners, so the network never sees black triangles. The
      other half stay as sharp as the validation photos;
    * brightness, contrast, saturation and sharpness change only mildly
      and hue not at all, because colour separates many species.
    """

    padding = math.ceil(BIRD_SAFE_PADDING * image_size)

    return transforms.Compose([
        ToRGB(),
        transforms.RandomResizedCrop(
            size=(image_size, image_size),
            scale=(0.4, 1.0),
            interpolation=InterpolationMode.BILINEAR
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([
            transforms.Pad(padding, padding_mode="reflect"),
            transforms.RandomRotation(
                degrees=BIRD_SAFE_ROTATION,
                interpolation=InterpolationMode.BILINEAR
            ),
            transforms.CenterCrop(image_size),
        ], p=0.5),
        transforms.ColorJitter(
            brightness=0.3, contrast=0.3, saturation=0.2, hue=0.0
        ),
        transforms.RandomAdjustSharpness(sharpness_factor=2.0, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
        transforms.RandomErasing(
            p=0.25, scale=(0.02, 0.2), value=0
        ),
    ])
