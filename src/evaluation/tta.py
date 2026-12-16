
import torch

from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.data.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_transforms
)


class TTATransform:

    def __init__(self, image_size=384):

        self.standard_transform = get_transforms(
            model_type="resnet18",
            image_size=image_size,
            is_training=False
        )

        self.resize = transforms.Resize(
            image_size,
            interpolation=InterpolationMode.BILINEAR
        )

        self.five_crop = transforms.FiveCrop(image_size)

        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                IMAGENET_MEAN,
                IMAGENET_STD
            )
        ])

    def __call__(self, image):

        image = image.convert("RGB")

        # Original validation preprocessing
        standard = self.standard_transform(image)

        # Five deterministic crops from the resized image
        resized = self.resize(image)

        crops = self.five_crop(resized)

        crops = torch.stack([
            self.normalize(crop)
            for crop in crops
        ])

        return standard, crops


@torch.inference_mode()
def predict_tta(model, standard, crops):

    model.eval()

    # Standard inference
    standard_probs = model(standard).softmax(dim=1)

    # Horizontal flip
    flipped_probs = model(
        standard.flip(dims=[3])
    ).softmax(dim=1)

    flip_probs = (
        standard_probs + flipped_probs
    ) / 2

    # Five crops and their horizontal flips
    multi_probs = []

    for i in range(crops.shape[1]):

        crop = crops[:, i]

        multi_probs.append(
            model(crop).softmax(dim=1)
        )

        multi_probs.append(
            model(crop.flip(dims=[3])).softmax(dim=1)
        )

    multicrop_probs = torch.stack(
        multi_probs,
        dim=0
    ).mean(dim=0)

    return {
        "standard": standard_probs,
        "flip": flip_probs,
        "multicrop": multicrop_probs
    }
