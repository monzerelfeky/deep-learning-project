"""Evaluate regression flip averaging and chroma gain on canonical validation images."""
import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from src.models.colorization import ResNet18UNet
from src.models.transfer import ResNet18Encoder
from src.data.color_space import normalized_lab_to_rgb
from src.evaluation.colorization_metrics import compute_colorization_metrics
from src.evaluation.tune_color_bins import validation_data, rank


@torch.inference_mode()
def predict_ab(model, x, flip=True, gain=1.0):
    ab = model(x)
    if flip:
        ab = (ab + model(x.flip(-1)).flip(-1)) / 2
    return ab * gain


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(
        "checkpoints/colorization/COL_EXP_01_frozen_l1/best_model.pt"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit validation images for smoke testing"
    )
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 598:
        parser.error("--limit must be between 1 and 598")
    
    out = Path("outputs/colorization") / datetime.now().strftime("flip_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = ResNet18UNet(encoder=ResNet18Encoder(pretrained=False, freeze_backbone=False))
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.to(args.device, memory_format=torch.channels_last).eval()
    size = state["config"]["data"]["image_size"]
    print("Epoch", state["epoch"], "resolution", size, flush=True)
    data = validation_data(size, args.limit)
    loader = DataLoader(data, batch_size=args.batch_size)
    variants = {"original": 1., "flip": 1., "flip_110": 1.10, "flip_125": 1.25}
    records, pictures = [], []
    ids = set(range(0, len(data), max(1, len(data) // 10)))
    count = 0
    for batch in loader:
        x = batch["encoder_input"].to(args.device, memory_format=torch.channels_last)
        light, rgb = [batch[k].to(args.device) for k in ("l", "rgb")]
        original = predict_ab(model, x, False)
        avg = (original + model(x.flip(-1)).flip(-1)) / 2
        idx = [i for i in range(len(x)) if count+i in ids]
        cols = [normalized_lab_to_rgb(light[idx], torch.zeros_like(avg[idx]))] if idx else []
        for name, gain in variants.items():
            pred = normalized_lab_to_rgb(light, original if name == "original" else avg * gain)
            if idx:
                cols.append(pred[idx])
            metrics = {k: v.tolist() for k, v in compute_colorization_metrics(pred, rgb).items()}
            for i, filename in enumerate(batch["file_name"]):
                records.append(dict(variant=name, file=filename, **{k:v[i] for k,v in metrics.items()}))
        if idx:
            pictures.append(torch.stack(cols+[rgb[idx]], dim=1).cpu())
        count += len(x)
        if count % 60 == 0:
            print(count, flush=True)
    if count != len(data) or count == 0:
        raise RuntimeError("Incomplete validation pass")
    rows = []
    for name, gain in variants.items():
        part = [r for r in records if r["variant"] == name]
        rows.append(dict(variant=name, gain=gain, flip=name!="original",
                         **{k: sum(r[k] for r in part)/count for k in metrics}))
    best = None if args.limit else min(rows, key=rank)
    report = dict(checkpoint=str(args.checkpoint), epoch=state["epoch"], image_size=size,
                  split="validation", count=count, rows=rows, recommended=best)
    print(json.dumps(report, indent=2))
    (out/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (out/"images.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    save_image(torch.cat(pictures).flatten(0,1), out/"comparison.png", nrow=6, padding=4, pad_value=1)
    if not args.no_mlflow:
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        import mlflow
        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("CUB_Colorization")
        with mlflow.start_run(run_name="validation_flip_gain"):
            mlflow.log_params({k: v for k,v in report.items() if k not in ("rows","recommended")})
            for row in rows:
                mlflow.log_metrics({row["variant"]+"/"+k: row[k] for k in metrics})
            mlflow.log_artifacts(str(out))


if __name__ == "__main__":
    main()

