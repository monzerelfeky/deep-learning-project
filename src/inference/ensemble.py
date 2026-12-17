"""Box-based classification ensemble (needs a bird box for the full ensemble).

    python -m src.inference.ensemble --image bird.jpg --bbox X Y W H
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]


from src.models.classifier import BirdClassifier
from src.models.transfer import ResNet18Encoder
from src.data.bounding_boxes import crop_bounding_box
from src.evaluation.tta import TTATransform


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model(path):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    cfg = checkpoint["config"]
    settings = cfg["experiment_settings"]

    encoder = ResNet18Encoder(
        pretrained=False,
        freeze_backbone=False
    )

    model = BirdClassifier(
        encoder=encoder,
        num_classes=cfg["num_classes"],
        dropout=settings.get("dropout", 0.0)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    return model.to(DEVICE).eval()


@torch.inference_mode()
def predict(image_path, bbox=None, full_image_only=False):

    metadata = json.loads(
        (ROOT / "configs/best_ensemble.json").read_text()
    )

    members = metadata["ensemble"]["members"]

    image = Image.open(image_path).convert("RGB")

    strong = load_model(
        ROOT / members[0]["checkpoint"]
    )

    transform = TTATransform(image_size=384)

    standard = transform.standard_transform(image)

    strong_probs = strong(
        standard.unsqueeze(0).to(DEVICE)
    ).softmax(dim=1)

    if full_image_only:
        return strong_probs.squeeze(0).cpu()

    if bbox is None:

        mapping = json.loads(
            (ROOT / "configs/cub_bounding_boxes.json").read_text()
        )

        bbox = mapping.get(Path(image_path).name)

    if bbox is None:
        raise ValueError(
            "Bounding box unavailable. Provide --bbox x y w h "
            "or use --full-image-only."
        )

    cropped = crop_bounding_box(
        image,
        bbox,
        margin=0.15
    )

    bbox_model = load_model(
        ROOT / members[1]["checkpoint"]
    )

    _, crops = transform(cropped)

    probabilities = []

    for crop in crops:

        crop = crop.unsqueeze(0).to(DEVICE)

        probabilities.append(
            bbox_model(crop).softmax(dim=1)
        )

        probabilities.append(
            bbox_model(
                crop.flip(dims=[3])
            ).softmax(dim=1)
        )

    bbox_probs = torch.stack(
        probabilities
    ).mean(dim=0)

    final_probs = (
        0.3 * strong_probs
        + 0.7 * bbox_probs
    )

    return final_probs.squeeze(0).cpu()


def predict_auto_crop(image_path):
    """
    Class probabilities from one model that finds and zooms in on the bird.

    Needs no bounding box, so it works on any photo.
    """

    # Imported here because it loads the dataset libraries, which the other modes don't need
    from src.evaluation.auto_crop import load_resnet18, load_settings, predict_photos

    settings = load_settings()

    model = load_resnet18(settings["checkpoint"], DEVICE)

    with Image.open(image_path) as image:
        # Phone photos can be stored sideways with a rotation note in the file
        results = predict_photos(model, [ImageOps.exif_transpose(image)], settings)

    return torch.from_numpy(results["auto_crop"][0])


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True
    )

    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float
    )

    parser.add_argument(
        "--full-image-only",
        action="store_true"
    )

    parser.add_argument(
        "--auto-crop",
        action="store_true",
        help="find the bird automatically instead of using a bounding box"
    )

    args = parser.parse_args()

    if args.auto_crop and (args.bbox or args.full_image_only):
        parser.error("--auto-crop can't be combined with --bbox or --full-image-only")

    if args.auto_crop:
        probabilities = predict_auto_crop(args.image)
    else:
        probabilities = predict(
            args.image,
            bbox=args.bbox,
            full_image_only=args.full_image_only
        )

    scores, classes = probabilities.topk(5)

    print("Top-5 predictions:")

    for score, label in zip(scores, classes):

        print(
            f"Class {label.item()}: "
            f"{score.item():.2%}"
        )


if __name__ == "__main__":
    main()
