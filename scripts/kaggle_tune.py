"""
Run one tuning job on Kaggle. The test set is never scored.

Runs as a Kaggle script with a T4 GPU and internet access:
    kaggle kernels push -p <folder> --accelerator NvidiaTeslaT4
<folder> holds this file and a kernel-metadata.json with your username.

The two jobs can run at the same time. Results appear in the Output tab: one folder per
config, mlflow_<JOB>.db with every run's curves, and status_<JOB>.json, which says
whether each step worked. A step that fails or hangs doesn't stop the other searches.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/monzerelfeky/deep-learning-project.git"
REVISION = "main"  # pin a commit hash for the final run
JOB = "grid"  # or "random_optuna"

V3 = "configs/tuning_v3.yaml"
RESNET18 = "configs/tuning_resnet18.yaml"
JOBS = {
    "grid": [(V3, "current"), (V3, "grid"),
             (RESNET18, "current"), (RESNET18, "grid"), (RESNET18, "random")],
    "random_optuna": [(V3, "random"), (V3, "optuna")],
}

SMOKE_TIMEOUT = 20 * 60
STEP_TIMEOUT = 150 * 60  # about twice what the longest search needs

REPO_DIR = Path("/tmp/repo")
OUTPUT_DIR = Path("/kaggle/working")

GPU_CHECK = (
    "import torch; assert torch.cuda.is_available(), 'No GPU: choose a T4'; "
    "torch.ones(8, device='cuda').sum().item(); "
    "print(torch.__version__, torch.cuda.get_device_name(0))"
)


def run(*command, cwd=None, timeout=None):
    """Run a command. Raises a SubprocessError if it fails or takes too long."""
    print("$", *command, flush=True)
    subprocess.run(command, cwd=cwd, check=True, timeout=timeout,
                   env={**os.environ, "TQDM_DISABLE": "1"})


def prepare():
    run(sys.executable, "-c", GPU_CHECK)
    run("env", "GIT_LFS_SKIP_SMUDGE=1", "git", "clone", "-q", REPO_URL, str(REPO_DIR))
    run("env", "GIT_LFS_SKIP_SMUDGE=1", "git", "checkout", "-q", REVISION, cwd=REPO_DIR)
    run("git", "log", "-1", "--oneline", cwd=REPO_DIR)
    run(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt", cwd=REPO_DIR)
    run(sys.executable, "-c", GPU_CHECK)  # the install must not replace CUDA PyTorch
    run(sys.executable, "-c", "import optuna, mlflow; print(optuna.__version__, mlflow.__version__)")
    # Download the photos now, so a slow download can't use up a step's time limit
    run(sys.executable, "-c", "from src.data.splitting import load_partitions; load_partitions()",
        cwd=REPO_DIR)


def link_results():
    """Write results straight to the Output tab, so a stopped job still leaves them."""
    for name in ("tuning_v3", "tuning_resnet18"):
        (OUTPUT_DIR / name).mkdir(parents=True, exist_ok=True)
        committed = REPO_DIR / "outputs" / name  # saved results would block a new search
        shutil.rmtree(committed, ignore_errors=True)
        committed.symlink_to(OUTPUT_DIR / name)


class Job:
    """Runs tuning steps one by one and writes down how each one ended."""

    def __init__(self):
        self.report = {"job": JOB, "revision": REVISION, "steps": {}}

    def attempt(self, config, strategy, *extra, timeout):
        """Run one step. Returns False if it failed, so later steps can still run."""
        step = " ".join([Path(config).stem, strategy, *extra])
        started = time.time()
        try:
            run(sys.executable, "-u", "-m", "src.training.tune", "--config", config,
                "--strategy", strategy, *extra, cwd=REPO_DIR, timeout=timeout)
            result = "ok"
        except subprocess.SubprocessError as error:
            result = f"failed: {error}"
            print(step, result, flush=True)

        self.report["steps"][step] = {
            "result": result, "minutes": round((time.time() - started) / 60, 1),
        }
        (OUTPUT_DIR / f"status_{JOB}.json").write_text(json.dumps(self.report, indent=2))
        if (REPO_DIR / "mlflow.db").exists():
            shutil.copy(REPO_DIR / "mlflow.db", OUTPUT_DIR / f"mlflow_{JOB}.db")
        return result == "ok"


def main():
    print(f"Job {JOB} at {REVISION}", flush=True)
    prepare()
    link_results()
    job = Job()

    # Quick check of every step first, so a broken step is known within minutes
    working, configs_seen = [], set()
    for config, strategy in JOBS[JOB]:
        if job.attempt(config, strategy, "--smoke", timeout=SMOKE_TIMEOUT):
            working.append((config, strategy))
            if config not in configs_seen:  # only a warning: the search itself works
                job.attempt(config, strategy, "--smoke", "--repeat-best", timeout=SMOKE_TIMEOUT)
            configs_seen.add(config)
    for database in (REPO_DIR / "mlflow.db", OUTPUT_DIR / f"mlflow_{JOB}.db"):
        database.unlink(missing_ok=True)  # holds only quick checks so far

    for config, strategy in working:
        # An unfinished search has no real best settings to repeat
        if job.attempt(config, strategy, timeout=STEP_TIMEOUT):
            job.attempt(config, strategy, "--repeat-best", timeout=STEP_TIMEOUT)

    print(json.dumps(job.report, indent=2))


if __name__ == "__main__":
    main()
