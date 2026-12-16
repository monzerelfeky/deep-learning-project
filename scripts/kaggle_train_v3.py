"""
Train a Scratch CNN V3 variant on Kaggle, without reading the test set.

Runs as a Kaggle script with a T4 GPU and internet access:
    kaggle kernels push -p <folder> --accelerator NvidiaTeslaT4
<folder> holds this file and a kernel-metadata.json with your username.

Results appear in the Output tab under runs/<RUN_NAME>/.
"""

import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/monzerelfeky/deep-learning-project.git"
REVISION = "feature/eda-preprocessing-v2"  # pin a commit hash for the final run
RUN_NAME = "scratch_v3_bird_safe"
OVERRIDES = [
    "data.augmentation=bird_safe",
    "data.num_workers=4",
    "train.evaluate_test=false",
]

REPO_DIR = Path("/tmp/repo")
RUNS_DIR = Path("/kaggle/working/runs")

GPU_CHECK = (
    "import torch; assert torch.cuda.is_available(), 'No GPU: choose a T4'; "
    "torch.ones(8, device='cuda').sum().item(); "
    "print(torch.__version__, torch.cuda.get_device_name(0))"
)


def run(*command, cwd=None, log_path=None):
    """Run a command, stream its output, and stop the script if it fails."""
    print("$", *command, flush=True)
    process = subprocess.Popen(
        command, cwd=cwd, text=True, bufsize=1,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    log = open(log_path, "w", encoding="utf-8") if log_path else None
    for line in process.stdout:
        print(line, end="", flush=True)
        if log:
            log.write(line)
            log.flush()
    if log:
        log.close()
    if process.wait() != 0:
        raise SystemExit(f"Command failed with exit code {process.returncode}")


def train(run_name, overrides, *extra, log_path=None):
    run(sys.executable, "-u", "-m", "src.training.train_scratch_v3",
        "--config", "configs/scratch_v3.yaml", "--run-name", run_name,
        *extra, "--set", *overrides, cwd=REPO_DIR, log_path=log_path)


def main():
    run(sys.executable, "-c", GPU_CHECK)

    run("env", "GIT_LFS_SKIP_SMUDGE=1", "git", "clone", "-q", REPO_URL, str(REPO_DIR))
    run("env", "GIT_LFS_SKIP_SMUDGE=1", "git", "checkout", "-q", REVISION, cwd=REPO_DIR)
    run("git", "log", "-1", "--oneline", cwd=REPO_DIR)
    run(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt", cwd=REPO_DIR)
    run(sys.executable, "-c", GPU_CHECK)  # the install must not replace CUDA PyTorch

    # Checkpoints go straight to the output folder, so a stopped run still leaves them
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (REPO_DIR / "checkpoints").mkdir(exist_ok=True)
    (REPO_DIR / "checkpoints" / "scratch_cnn_v3").symlink_to(RUNS_DIR)

    train("smoke", [*OVERRIDES, "train.epochs=1", "tracking.enabled=false"], "--max-batches", "2")
    shutil.rmtree(RUNS_DIR / "smoke")

    train(RUN_NAME, OVERRIDES, log_path=RUNS_DIR / f"{RUN_NAME}.log")

    run_dir = RUNS_DIR / RUN_NAME
    expected = ["history.csv", "config.yaml", "final_metrics.json",
                "val_predictions.pt", "best_model.pt"]
    missing = [name for name in expected if not (run_dir / name).exists()]
    if missing:
        raise SystemExit(f"Missing results: {missing}")
    if (run_dir / "test_predictions.pt").exists():
        raise SystemExit("The test set was scored, which this run must not do.")
    print("Done:", run_dir)


if __name__ == "__main__":
    main()
