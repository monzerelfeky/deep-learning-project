import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision.transforms.functional import pil_to_tensor
from torchvision.utils import save_image

from src.data.color_space import (
    normalized_lab_to_rgb,
    prepare_encoder_input,
    rgb_to_normalized_lab,
)
from src.data.colorization_dataset import ColorizationDataset
from src.data.colorization_transforms import get_colorization_transforms
from src.data.dataset import load_cub_dataset
from src.evaluation.colorization_metrics import compute_colorization_metrics
from src.models.colorization import ResNet18UNet
from src.models.colorization_bins import ResNet18ColorBinUNet
from src.models.transfer import ResNet18Encoder

REG = Path(
    "checkpoints/colorization/"
    "COL_EXP_04_frozen_combined_full_recovery/best_model.pt"
)
BINS = Path(
    "checkpoints/colorization_bins/"
    "COL_EXP_07A_bins_unweighted/best_delta_e.pt"
)
METRICS = ("psnr", "mae", "ssim", "delta_e")


def load_model(model_class, checkpoint_path, device):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    encoder = ResNet18Encoder(
        pretrained=False,
        freeze_backbone=False,
    )

    model = model_class(encoder=encoder)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device).eval()

    return (
        model,
        checkpoint["epoch"],
        checkpoint["config"]["data"]["image_size"],
    )


@torch.inference_mode()
def predict_ab(model, x, flip=True, gain=1.0):
    ab = model(x)
    if flip:
        ab = (ab + model(x.flip(-1)).flip(-1)) / 2
    return ab * gain


@torch.inference_mode()
def predict_bins(model, x, temperature, output_size):

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    logits = model(x)

    return model.color_bins.decode(
        logits.float(),
        temperature=temperature,
        output_size=output_size,
    )


def grayscale(light):
    return normalized_lab_to_rgb(light, light.new_zeros(
        (len(light), 2, *light.shape[-2:])
    ))


def colorize(reg, bins, light):
    x = prepare_encoder_input(light)
    reg_ab = predict_ab(reg, x, flip=True, gain=1.0)
    bin_ab = predict_bins(bins, x, 0.75, light.shape[-2:])
    return normalized_lab_to_rgb(light, 0.60 * reg_ab + 0.40 * bin_ab)


def save_grid(rows, titles, path):
    fig, axes = plt.subplots(
        len(rows), len(titles), figsize=(3 * len(titles), 2.8 * len(rows)),
        squeeze=False,
    )
    for row_index, (_, filename, panels) in enumerate(rows):
        for col, panel in enumerate(panels):
            axes[row_index, col].imshow(panel.permute(1, 2, 0).clamp(0, 1))
            axes[row_index, col].set_xticks([])
            axes[row_index, col].set_yticks([])
        axes[row_index, 0].set_ylabel(Path(filename).stem, fontsize=7)
    for ax, title in zip(axes[0], titles):
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def run_ddcolor(loader, repo, out, tag):
    input_dir = out / "ddcolor_inputs"
    input_dir.mkdir()
    stems = []
    for batch in loader:
        for image in grayscale(batch["l"]):
            stem = f"{tag}_{len(stems):05d}"
            save_image(image, input_dir / f"{stem}.png")
            stems.append(stem)

    subprocess.run([
        sys.executable, "scripts/infer.py",
        "--model_name", "ddcolor_modelscope",
        "--input", str(input_dir.resolve()),
    ], cwd=repo, check=True)

    expected = set(stems)
    found = {}
    for path in (repo / "results").rglob("*"):
        if path.is_file() and path.stem in expected and path.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".webp"
        }:
            if path.stem in found:
                raise RuntimeError(f"Duplicate DDColor output for {path.stem}")
            found[path.stem] = path

    missing = expected - found.keys()
    if missing:
        raise RuntimeError(f"Missing {len(missing)} DDColor outputs: {sorted(missing)[:5]}")
    return [found[stem] for stem in stems]


def load_predictions(paths, device):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(pil_to_tensor(image.convert("RGB")).float() / 255.0)
    return torch.stack(images).to(device)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Frozen EXP-10 colorization")
    parser.add_argument("mode", choices=("infer", "test"))
    parser.add_argument("--image", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--regression-checkpoint", type=Path, default=REG)
    parser.add_argument("--bins-checkpoint", type=Path, default=BINS)
    parser.add_argument("--ddcolor-repo", type=Path)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.mode == "infer" and args.image is None:
        parser.error("infer requires --image")
    if args.mode == "test" and args.ddcolor_repo:
        if not (args.ddcolor_repo / "scripts/infer.py").is_file():
            parser.error("DDColor inference script is missing")

    reg, reg_epoch, reg_size = load_model(
        ResNet18UNet, args.regression_checkpoint, args.device
    )
    bins, bin_epoch, bin_size = load_model(
        ResNet18ColorBinUNet, args.bins_checkpoint, args.device
    )
    if (reg_epoch, bin_epoch, reg_size, bin_size) != (1, 18, 256, 256):
        raise ValueError("Expected frozen EXP-10 checkpoints at epochs 1 and 18, size 256")

    if args.mode == "infer":
        transform = get_colorization_transforms(256, is_training=False)
        with Image.open(args.image) as image:
            rgb = transform(ImageOps.exif_transpose(image).convert("RGB"))
        light, _ = rgb_to_normalized_lab(rgb.unsqueeze(0).to(args.device))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_image(colorize(reg, bins, light).cpu(), args.out)
        print(f"Saved {args.out}")
        return

    args.out.mkdir(parents=True, exist_ok=False)
    records = load_cub_dataset("test")
    assert len(records) == 5794, f"Unexpected official test count: {len(records)}"
    loader = DataLoader(
        ColorizationDataset(records, image_size=256, is_training=False),
        batch_size=args.batch_size, shuffle=False, num_workers=0,
    )

    dd_paths = None
    if args.ddcolor_repo:
        tag = datetime.now().strftime("cub_test_%Y%m%d_%H%M%S_%f")
        dd_paths = run_ddcolor(loader, args.ddcolor_repo.resolve(), args.out, tag)

    titles = ["Grayscale", "EXP-10"]
    if dd_paths is not None:
        titles.append("DDColor")
    titles.append("Ground truth")

    totals = {name: dict.fromkeys(METRICS, 0.0) for name in titles[:-1]}
    fixed_ids = {round(i * (len(records) - 1) / 7) for i in range(8)}
    fixed_examples = []
    largest_errors = []
    count = 0

    for batch in loader:
        light = batch["l"].to(args.device)
        target = batch["rgb"].to(args.device)
        variants = {
            "Grayscale": grayscale(light),
            "EXP-10": colorize(reg, bins, light),
        }
        if dd_paths is not None:
            variants["DDColor"] = load_predictions(
                dd_paths[count:count + len(light)], args.device
            )

        for name, pred in variants.items():
            assert pred.shape == target.shape
            metrics = compute_colorization_metrics(pred, target)
            for key in METRICS:
                totals[name][key] += metrics[key].double().sum().item()
            if name == "EXP-10":
                errors = metrics["delta_e"].tolist()

        for i, error in enumerate(errors):
            fixed = count + i in fixed_ids
            difficult = len(largest_errors) < 4 or error > largest_errors[-1][0]
            if fixed or difficult:
                panels = [pred[i].cpu() for pred in variants.values()]
                row = (error, batch["file_name"][i], [*panels, target[i].cpu()])
                if fixed:
                    fixed_examples.append(row)
                if difficult:
                    largest_errors.append(row)
                    largest_errors.sort(key=lambda item: item[0], reverse=True)
                    del largest_errors[4:]

        count += len(light)
        if count % 512 == 0 or count == len(records):
            print(f"Evaluated {count}/{len(records)}", flush=True)

    assert count == len(records)
    report = {
        "split": "official_test",
        "images": count,
        "exp10": {
            "regression_checkpoint": str(args.regression_checkpoint),
            "bins_checkpoint": str(args.bins_checkpoint),
            "regression_weight": 0.6,
            "bins_weight": 0.4,
            "regression_flip": True,
            "temperature": 0.75,
        },
        "ddcolor": "ddcolor_modelscope, external pretrained baseline" if dd_paths else None,
        "metrics": {
            name: {key: value / count for key, value in sums.items()}
            for name, sums in totals.items()
        },
        "fixed_examples": [name for _, name, _ in fixed_examples],
        "largest_exp10_delta_e": [
            {"file_name": name, "delta_e": error}
            for error, name, _ in largest_errors
        ],
    }
    (args.out / "test_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    save_grid(fixed_examples, titles, args.out / "test_examples.png")
    save_grid(largest_errors, titles, args.out / "test_failure_cases.png")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
