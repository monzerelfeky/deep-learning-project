"""
Export tracked experiment runs to one flat table (CSV + Markdown) for the report.

    python -m src.utils.export_runs                                   # sqlite:///mlflow.db
    python -m src.utils.export_runs --uri file:./mlruns               # colorization store
    python -m src.utils.export_runs --json path/to/mlflow_run_export.json

Each row is one run: experiment, name, status, start time, duration, a few
headline parameters and the final (or best) value of every logged metric.
--json reads exports shaped as [{"run_name", "run_id", "status", "metrics":
{key: [{"step", "value"}, ...]}}], as produced on the Kaggle colorization runs,
and reports the best epoch by the first metric of --best (default val_delta_e).
"""

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

STATUS = {1: "RUNNING", 2: "SCHEDULED", 3: "FINISHED", 4: "FAILED", 5: "KILLED"}
HEADLINE_PARAMS = ("decoder.type", "encoder.checkpoint", "train.epochs", "train.lr",
                   "train.batch_size", "epochs", "lr", "learning_rate", "batch_size",
                   "weight_decay", "optimizer", "image_size", "mode")
MARKDOWN_COLUMNS = (
    "experiment", "run", "run_id", "status", "started", "minutes",
    "best_by", "best_epoch", "epochs_logged",
    # classification
    "final_val_accuracy", "final_test_accuracy", "final_test_top5_accuracy",
    "final_test_macro_f1", "final_test_tta_accuracy",
    # captioning
    "final_val_cider", "final_test_bleu4", "final_test_meteor", "final_test_rouge_l",
    "final_test_cider",
    # colorization
    "val_psnr", "val_delta_e", "val_mae", "val_ssim",
)
LOWER_IS_BETTER =("loss", "delta_e", "mae", "error")


def _ms_to_iso(ms):
    return dt.datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M") if ms else ""


def from_mlflow(uri: str):
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=uri)
    rows = []
    for exp in client.search_experiments():
        for run in client.search_runs([exp.experiment_id], max_results=5000):
            info, data = run.info, run.data
            ended = info.end_time
            status = info.status
            if status == "RUNNING" and not ended:
                status = "INTERRUPTED"  # process stopped without closing the run
            row = {
                "source": uri, "experiment": exp.name, "run": info.run_name,
                "run_id": info.run_id[:8], "status": status,
                "started": _ms_to_iso(info.start_time),
                "minutes": round((ended - info.start_time) / 60000, 1) if ended else "",
            }
            row.update({f"param:{k}": v for k, v in data.params.items() if k in HEADLINE_PARAMS})
            row.update({k: round(v, 4) for k, v in data.metrics.items()})
            rows.append(row)
    return rows


def from_json(path: Path, best_keys):
    rows = []
    for run in json.loads(Path(path).read_text()):
        metrics = run.get("metrics", {})
        key = next((k for k in best_keys if metrics.get(k)), None)
        row = {"source": Path(path).name, "experiment": str(run.get("experiment_id", "")),
               "run": run["run_name"], "run_id": run["run_id"][:8],
               "status": STATUS.get(run.get("status"), run.get("status"))}
        if key:
            series = metrics[key]
            lower = any(word in key for word in LOWER_IS_BETTER)
            best = (min if lower else max)(series, key=lambda p: p["value"])
            row.update(best_by=key, best_epoch=best["step"], epochs_logged=len(series))
            for name, points in metrics.items():
                at = next((p["value"] for p in points if p["step"] == best["step"]), None)
                if at is not None:
                    row[name] = round(at, 4)
        rows.append(row)
    return rows


def write(rows, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = []
    for row in rows:
        columns.extend(k for k in row if k not in columns)
    with open(out_dir / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    # The Markdown view keeps identity columns and headline metrics only; the CSV has all.
    keep = [c for c in columns if c in MARKDOWN_COLUMNS]
    lines = ["| " + " | ".join(keep) + " |", "|" + "---|" * len(keep)]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c, "")) for c in keep) + " |")
    (out_dir / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} runs -> {out_dir / stem}.csv / .md")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uri", default=None, help="MLflow tracking URI (default sqlite:///mlflow.db)")
    parser.add_argument("--json", default=None, help="exported runs JSON instead of an MLflow store")
    parser.add_argument("--best", nargs="+", default=["val_delta_e", "val_loss_total"],
                        help="metrics that pick the best epoch for --json, first present wins")
    parser.add_argument("--out", default="outputs/tracking")
    parser.add_argument("--name", default=None, help="file stem (default from the source)")
    args = parser.parse_args(argv)

    if args.json:
        rows = from_json(Path(args.json), args.best)
        stem = args.name or "runs_" + Path(args.json).stem.split("-")[-1]
    else:
        uri = args.uri or "sqlite:///mlflow.db"
        rows = from_mlflow(uri)
        stem = args.name or ("runs_" + uri.split(":")[0].replace("sqlite", "mlflow_db"))
    write(rows, Path(args.out), stem)


if __name__ == "__main__":
    main()
