"""
Run one tuning job on Kaggle. The test set is never scored.

Runs as a Kaggle script with a T4 GPU and internet access:
    kaggle kernels push -p <folder> --accelerator NvidiaTeslaT4
<folder> holds this file and a kernel-metadata.json with your username.

The two jobs can run at the same time. Results appear in the Output tab: one folder per
config, mlflow_<JOB>.db with every run's curves, and status_<JOB>.json, which says
whether each step worked. A search that fails doesn't stop the other searches.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/monzerelfeky/deep-learning-project.git"
REVISION = "feature/optuna-tuning"  # pin a commit hash for the final run
JOB = "grid"

V3 = "configs/tuning_v3.yaml"
RESNET18 = "configs/tuning_resnet18.yaml"
JOBS = {
    "grid": [(V3, "current"), (V3, "grid"),
             (RESNET18, "current"), (RESNET18, "grid"), (RESNET18, "random")],
    "random_optuna": [(V3, "random"), (V3, "optuna")],
}

REPO_DIR = Path("/tmp/repo")
OUTPUT_DIR = Path("/kaggle/working")

GPU_CHECK = (
    "import torch; assert torch.cuda.is_available(), 'No GPU: choose a T4'; "
    "torch.ones(8, device='cuda').sum().item(); "
    "print(torch.__version__, torch.cuda.get_device_name(0))"
)


def run(*command, cwd=None):
    """Run a command and stop the script if it fails."""
    print("$", *command, flush=True)
    subprocess.run(command, cwd=cwd, check=True, env={**os.environ, "TQDM_DISABLE": "1"})


def tune(config, strategy, *extra):
    run(sys.executable, "-u", "-m", "src.training.tune",
        "--config", config, "--strategy", strategy, *extra, cwd=REPO_DIR)


def prepare():
    run(sys.executable, "-c", GPU_CHECK)
    run("env", "GIT_LFS_SKIP_SMUDGE=1", "git", "clone", "-q", REPO_URL, str(REPO_DIR))
    run("env", "GIT_LFS_SKIP_SMUDGE=1", "git", "checkout", "-q", REVISION, cwd=REPO_DIR)
    run("git", "log", "-1", "--oneline", cwd=REPO_DIR)
    run(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt", cwd=REPO_DIR)
    run(sys.executable, "-c", GPU_CHECK)  # the install must not replace CUDA PyTorch


def link_results():
    """Write results straight to the Output tab, so a stopped job still leaves them."""
    for name in ("tuning_v3", "tuning_resnet18"):
        (OUTPUT_DIR / name).mkdir(parents=True, exist_ok=True)
        (REPO_DIR / "outputs" / name).symlink_to(OUTPUT_DIR / name)


def main():
    steps = JOBS[JOB]
    prepare()

    for config, strategy in steps:
        tune(config, strategy, "--smoke")
    (REPO_DIR / "mlflow.db").unlink(missing_ok=True)
    link_results()

    status = {}
    for config, strategy in steps:
        for extra in ([], ["--repeat-best"]):
            step = " ".join([Path(config).stem, strategy, *extra])
            started = time.time()
            try:
                tune(config, strategy, *extra)
                result = "ok"
            except subprocess.CalledProcessError as error:
                result = f"failed with exit code {error.returncode}"
            status[step] = {"result": result, "minutes": round((time.time() - started) / 60, 1)}
            (OUTPUT_DIR / f"status_{JOB}.json").write_text(json.dumps(status, indent=2))
            if (REPO_DIR / "mlflow.db").exists():
                shutil.copy(REPO_DIR / "mlflow.db", OUTPUT_DIR / f"mlflow_{JOB}.db")
            if result != "ok":
                break  # an unfinished search has no real best settings to repeat

    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
