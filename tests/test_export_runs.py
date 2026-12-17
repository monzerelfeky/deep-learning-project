import csv
import json

from src.utils.export_runs import from_json, write


def _export(tmp_path):
    runs = [
        {"run_name": "regression", "run_id": "abcdef123456", "experiment_id": "1", "status": 3,
         "metrics": {"val_delta_e": [{"step": 1, "value": 14.0}, {"step": 2, "value": 13.1},
                                     {"step": 3, "value": 13.5}],
                     "val_psnr": [{"step": 1, "value": 23.0}, {"step": 2, "value": 24.2},
                                  {"step": 3, "value": 24.4}]}},
        {"run_name": "smoke", "run_id": "0123456789ab", "status": 3, "metrics": {}},
    ]
    path = tmp_path / "export.json"
    path.write_text(json.dumps(runs))
    return path


def test_json_runs_report_metrics_at_the_best_epoch(tmp_path):
    rows = from_json(_export(tmp_path), ["val_delta_e"])
    best = rows[0]
    # Delta E is lower-is-better, so epoch 2 wins and PSNR is read at that epoch, not its max.
    assert (best["best_epoch"], best["val_delta_e"], best["val_psnr"]) == (2, 13.1, 24.2)
    assert best["status"] == "FINISHED" and best["run_id"] == "abcdef12"
    assert "best_epoch" not in rows[1]


def test_write_produces_csv_and_compact_markdown(tmp_path):
    rows = from_json(_export(tmp_path), ["val_delta_e"])
    rows[0]["param:lr"] = "0.001"
    write(rows, tmp_path / "out", "runs")
    with open(tmp_path / "out" / "runs.csv", newline="") as f:
        table = list(csv.DictReader(f))
    assert len(table) == 2 and table[0]["param:lr"] == "0.001"
    markdown = (tmp_path / "out" / "runs.md").read_text()
    assert markdown.splitlines()[0].startswith("| experiment | run | run_id | status |")
    assert "param:lr" not in markdown and markdown.count("\n") == 4
