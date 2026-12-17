"""CUB-200-2011 dataset for image colorization."""

from torch.utils.data import Dataset

from src.data.color_space import (
    rgb_to_normalized_lab,
    prepare_encoder_input,
)

from src.data.colorization_transforms import (
    get_colorization_transforms,
)


class ColorizationDataset(Dataset):
    """Return aligned grayscale and color image pairs."""

    def __init__(
        self,
        hf_dataset,
        image_size: int = 256,
        is_training: bool = False,
    ):
        self.dataset = hf_dataset

        self.transform = get_colorization_transforms(
            image_size=image_size,
            is_training=is_training,
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        sample = self.dataset[index]

        image = sample["image"].convert("RGB")

        # Apply geometric transformations once.
        rgb = self.transform(image)

        # Generate aligned lightness and color targets.
        l, ab = rgb_to_normalized_lab(rgb)

        # Prepare the pretrained ResNet18 input.
        encoder_input = prepare_encoder_input(l)

        return {
            "l": l,
            "ab": ab,
            "rgb": rgb,
            "encoder_input": encoder_input,
            "label": int(sample["label"]),
            "file_name": sample["file_name"],
        }