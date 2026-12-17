"""
Find the bird in a photo with the classifier itself, without human boxes.

The last feature map of a trained encoder is strongest where the network
sees a bird. The box around its largest strong region is a rough but
useful guess, and only needs the photo.
"""

import numpy as np
import torch
from scipy import ndimage
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.data.transforms import ToRGB, get_normalization


def box_from_activation(activation, image_size, threshold):
    """
    Turn a 2D activation map into a bird box (x, y, width, height).

    activation : array [rows, columns] covering the whole photo
    image_size : (width, height) of the photo in pixels
    threshold : share of the map's range that counts as "bird", 0 to 1
    """

    if not 0 < threshold <= 1:
        raise ValueError("threshold must be above 0 and at most 1.")

    width, height = image_size
    activation = np.asarray(activation, dtype=np.float64)
    rows, columns = activation.shape
    value_range = activation.max() - activation.min()

    if value_range == 0:
        return (0.0, 0.0, float(width), float(height))

    strong = (activation - activation.min()) / value_range >= threshold
    regions, count = ndimage.label(strong)
    sizes = ndimage.sum(strong, regions, range(1, count + 1))
    row, column = np.where(regions == 1 + np.argmax(sizes))

    cell_width, cell_height = width / columns, height / rows

    return (
        float(column.min() * cell_width),
        float(row.min() * cell_height),
        float((column.max() - column.min() + 1) * cell_width),
        float((row.max() - row.min() + 1) * cell_height),
    )


@torch.inference_mode()
def find_bird_box(model, image, threshold=0.2, image_size=384, model_type="resnet18"):
    """
    Return the bird box (x, y, width, height) in pixels of a PIL photo.

    The whole photo is used: its shorter side is resized to image_size
    and nothing is cropped. model is a BirdClassifier in eval mode.
    """

    transform = transforms.Compose([
        ToRGB(),
        transforms.Resize(image_size, interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(*get_normalization(model_type)),
    ])
    device = next(model.parameters()).device
    features = model.encoder.forward_features(transform(image).unsqueeze(0).to(device))

    return box_from_activation(
        features[0].relu().sum(dim=0).cpu().numpy(), image.size, threshold
    )
