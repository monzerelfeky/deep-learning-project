"""
Classify bird photos with any trained classification checkpoint (Task 1.2 inference).

    python -m src.inference.classifier --image bird.jpg
    python -m src.inference.classifier --image a.jpg b.jpg --checkpoint <best_model.pt> --top-k 3
    python -m src.inference.classifier --image bird.jpg --auto-crop      # ResNet18: zoom in on the bird

The default checkpoint is the full-image ResNet18 with stronger regularization,
the project's standalone classifier and shared visual encoder (79.62% test).
Prints the top-k species with probabilities; --json writes them to a file.
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch
from PIL import Image, ImageOps

from src.data.transforms import get_transforms
from src.models.loading import class_names, load_classifier

DEFAULT_CHECKPOINT = "checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt"

Prediction = List[Tuple[str, float]]


def open_rgb(image: Union[str, Path, Image.Image]) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as file:
            # Phone photos can be stored sideways with a rotation flag in the file
            return ImageOps.exif_transpose(file).convert("RGB")
    return image.convert("RGB")


class Classifier:
    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT, device: Optional[str] = None):
        self.checkpoint_path = str(checkpoint_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        loaded = load_classifier(checkpoint_path)
        self.model = loaded.model.to(self.device)
        self.model_type = loaded.model_type
        self.image_size = loaded.image_size
        self.architecture = loaded.architecture
        self.transform = get_transforms(self.model_type, self.image_size, is_training=False)
        self.names = class_names()

    @torch.inference_mode()
    def probabilities(self, images: Sequence[Union[str, Path, Image.Image]]) -> torch.Tensor:
        batch = torch.stack([self.transform(open_rgb(image)) for image in images]).to(self.device)
        return self.model(batch).float().softmax(dim=1).cpu()

    def auto_crop_probabilities(self, images: Sequence[Union[str, Path, Image.Image]]) -> torch.Tensor:
        """Average of the full photo and an automatic crop around the bird (ResNet18 only)."""
        if self.model_type != "resnet18":
            raise ValueError("--auto-crop needs a ResNet18 checkpoint (it localizes with its feature map).")
        from src.evaluation.auto_crop import load_settings, predict_photos

        settings = dict(load_settings(), checkpoint=self.checkpoint_path)
        results = predict_photos(self.model, [open_rgb(image) for image in images], settings)
        return torch.from_numpy(results["auto_crop"])

    def predict(self, images, top_k: int = 5, auto_crop: bool = False) -> List[Prediction]:
        probs = self.auto_crop_probabilities(images) if auto_crop else self.probabilities(images)
        scores, labels = probs.topk(top_k, dim=1)
        return [[(self.names[label], float(score)) for score, label in zip(row_s, row_l)]
                for row_s, row_l in zip(scores.tolist(), labels.tolist())]


def predict(checkpoint_path, image_path, output_path=None, top_k=5, auto_crop=False) -> Prediction:
    """Task API used by the CLI: image file -> [(species, probability), ...]."""
    result = Classifier(checkpoint_path).predict([image_path], top_k=top_k, auto_crop=auto_crop)[0]
    if output_path:
        Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Classify bird photos into the 200 CUB species.")
    parser.add_argument("--image", required=True, nargs="+")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--auto-crop", action="store_true",
                        help="also classify an automatic crop around the bird and average (ResNet18)")
    parser.add_argument("--json", default=None, help="write the predictions to this file")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    classifier = Classifier(args.checkpoint, args.device)
    predictions = classifier.predict(args.image, top_k=args.top_k, auto_crop=args.auto_crop)
    print(f"Model: {classifier.architecture} ({args.checkpoint})")
    for image, prediction in zip(args.image, predictions):
        print(f"\n{image}")
        for rank, (name, score) in enumerate(prediction, start=1):
            print(f"  {rank}. {name:32s} {score:6.1%}")
    if args.json:
        payload = [{"image": str(i), "top_k": [{"species": n, "probability": s} for n, s in p]}
                   for i, p in zip(args.image, predictions)]
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return predictions


if __name__ == "__main__":
    main()
