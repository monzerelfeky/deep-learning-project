"""BIN-13. Sweep saved CUB validation checkpoints, never the official test split."""
import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.data.color_space import normalized_lab_to_rgb
from src.evaluation.colorization_metrics import compute_colorization_metrics
from src.models.colorization_bins import ResNet18ColorBinUNet
from src.models.transfer import ResNet18Encoder

RUNS = ("COL_EXP_07A_bins_unweighted", "COL_EXP_07B_bins_weighted")
TEMPS = (.1, .2, .3, .38, .5, .75, 1.)
FILES = ("best_delta_e.pt", "best_psnr.pt", "best_chroma_mae.pt")


def validation_data(size, limit):
    from src.data import splitting as s
    from src.data.colorization_dataset import ColorizationDataset

    train = s.load_cub_dataset("train")
    exclusions = s.load_data_config()["exclusions"]["train_leakage"]
    _, ids, _ = s.apply_exclusions(
        train, *s.load_split_indices(train), [x["file_name"] for x in exclusions]
    )
    if len(ids) != 598 or len(set(ids)) != 598:
        raise ValueError("Expected the canonical 598 validation images")
    data = ColorizationDataset(train.select(ids), image_size=size, is_training=False)
    return Subset(data, range(limit)) if limit else data


def checkpoints(folder):
    seen = set()
    for name in FILES:
        path = folder / name
        if not path.exists():
            raise FileNotFoundError(path)
        state = torch.load(path, weights_only=True, map_location="cpu")
        key = (state.get("mlflow_run_id"), state["epoch"])
        if key not in seen:
            seen.add(key)
            yield path, state


def rank(row):
    return (row["delta_e"], row["chroma_mae"], row["chroma_ratio_error"], -row["psnr"])


@torch.inference_mode()
def sweep(model, loader, device, temps, example_ids):
    model.eval()
    totals = {t: {} for t in temps}
    examples = []
    count = 0
    for batch in loader:
        light, rgb = (batch[k].to(device) for k in ("l", "rgb"))
        x = batch["encoder_input"].to(device)
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            logits = model(x)
        pick = [i for i in range(len(x)) if count + i in example_ids]
        columns = [normalized_lab_to_rgb(light[pick], torch.zeros_like(rgb[pick, :2]))] if pick else []
        for t in temps:
            ab = model.color_bins.decode(logits.float(), temperature=t, output_size=light.shape[-2:])
            pred = normalized_lab_to_rgb(light.float(), ab.float())
            for k, values in compute_colorization_metrics(pred, rgb).items():
                totals[t][k] = totals[t].get(k, 0.) + values.double().sum()
            if pick:
                columns.append(pred[pick])
        if pick:
            examples.append(torch.stack(columns + [rgb[pick]], dim=1).cpu())
        count += len(x)
    if not count or count != len(loader.dataset):
        raise RuntimeError("Incomplete validation pass")
    rows = []
    for t, scores in totals.items():
        metrics = {k: v.item() / count for k, v in scores.items()}
        if not all(map(math.isfinite, metrics.values())):
            raise ValueError("Invalid metric")
        rows.append(dict(temperature=t, samples=count, **metrics))
    return rows, torch.cat(examples) if examples else None


def charts(out, groups, temps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, key in zip(axes.flat, ("delta_e", "psnr", "mae", "ssim", "chroma_mae", "chroma_ratio")):
        for tag, rows in groups.items():
            ax.plot(temps, [r[key] for r in rows], "o-", label=tag)
        ax.axvline(.38, color="grey", ls=":")
        if key == "chroma_ratio":
            ax.axhline(1, color="grey", ls="--")
        ax.set(xlabel="Temperature", ylabel=key.replace("_", " "))
        ax.grid(alpha=.18)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, .14, 1, 1))
    fig.savefig(out / "curves.png")
    plt.close(fig)


def grid(out, tag, images, temps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = ["Gray", *[f"T={t:g}" for t in temps], "Original"]
    fig, axes = plt.subplots(len(images), len(titles), squeeze=False,
                             figsize=(2 * len(titles), 2 * len(images)))
    for i, row in enumerate(images):
        for j, image in enumerate(row):
            axes[i, j].imshow(image.permute(1, 2, 0).clamp(0, 1).numpy())
            axes[i, j].axis("off")
            if not i:
                axes[i, j].set_title(titles[j])
    fig.tight_layout(pad=.25)
    fig.savefig(out / f"{tag}.png", dpi=115)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("checkpoints/colorization_bins"))
    parser.add_argument("--runs", nargs="+", default=RUNS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Smoke test only, disables selection")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 598:
        parser.error("limit must be 1..598")
    if len(set(args.runs)) != len(args.runs):
        parser.error("Duplicate run")
    out = Path("outputs/colorization_bins") / datetime.now().strftime("sweep_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    groups, all_rows = {}, []
    model = ResNet18ColorBinUNet(encoder=ResNet18Encoder(pretrained=False, freeze_backbone=False))
    loader = None
    for run in args.runs:
        for path, state in checkpoints(args.root / run):
            config = state["config"]
            size = config["data"]["image_size"]
            weighted = config["loss"]["rebalancing"]
            if run in RUNS and weighted != (run == RUNS[1]):
                raise ValueError(f"Unexpected rebalancing for {path}")
            if not args.limit and (size != 256 or run not in RUNS):
                raise ValueError("Full selection expects EXP-07A/B at 256")
            if loader is None:
                resolution = size
                data = validation_data(size, args.limit)
                loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers,
                                    shuffle=False, persistent_workers=args.workers > 0)
                ids = sorted({round(i * (len(data)-1) / 7) for i in range(8)})
                (out / "examples.json").write_text(json.dumps([data[i]["file_name"] for i in ids]))
            if size != resolution:
                raise ValueError("Different resolutions")
            model.load_state_dict(state["model_state_dict"], strict=True)
            model.to(args.device)
            tag = f"{run}_e{state['epoch']}"
            print("Evaluating", tag, "weighted", weighted, flush=True)
            rows, pictures = sweep(model, loader, args.device, TEMPS, ids)
            grid(out, tag, pictures, TEMPS)
            baseline = next(r for r in rows if r["temperature"] == .38)
            for row in rows:
                row.update(run=run, checkpoint=str(path), epoch=state["epoch"],
                           weighted=weighted, image_size=size, source_id=state.get("mlflow_run_id"),
                           delta_e_gain=baseline["delta_e"] - row["delta_e"],
                           psnr_gain=row["psnr"] - baseline["psnr"])
            groups[tag] = rows
            all_rows.extend(rows)
            print("Best in group", min(rows, key=rank), flush=True)
            with (out / "metrics.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(all_rows)
    charts(out, groups, TEMPS)
    best = None if args.limit else min(all_rows, key=rank)
    summary = dict(split="validation", smoke=bool(args.limit), recommended_bin=best,
                   best_chroma=None if args.limit else min(all_rows, key=lambda r: r["chroma_mae"]),
                   results=all_rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Output", out, "Recommended bin", best)
    if not args.no_mlflow:
        import os
        os.environ['MLFLOW_ALLOW_FILE_STORE'] = 'true'
        import mlflow
        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("CUB_Color_Bin_Colorization")
        with mlflow.start_run(run_name="BIN13_smoke" if args.limit else "BIN13_validation"):
            mlflow.log_params({"temperatures": str(TEMPS), "split": "validation",
                               "runs": str(args.runs), "samples": len(data), "device": args.device})
            for tag, rows in groups.items():
                for i, row in enumerate(rows):
                    mlflow.log_metrics({f"{tag}/{k}": v for k, v in row.items()
                                        if isinstance(v, float)}, step=i)
            mlflow.log_artifacts(str(out))


if __name__ == "__main__":
    main()


