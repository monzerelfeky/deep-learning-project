"""
One command line for every task of the project (spec 5.3).

    python -m src.cli <command> --task <task> [options]

    commands  train | evaluate | predict | gradcam | tune | compare-tuning | eda | export-runs | app | routes
    tasks     classification (cls) | colorization (color) | captioning (caption)

Examples:

    python -m src.cli train    --task classification --model resnet18 --config configs/transfer_strong_regularization.yaml
    python -m src.cli train    --task classification --model scratch          # Scratch CNN V3
    python -m src.cli train    --task colorization --run-name my_run
    python -m src.cli train    --task captioning --run-name transformer_resnet18
    python -m src.cli evaluate --task classification --out outputs/final_evaluation/run1
    python -m src.cli evaluate --task captioning --split test
    python -m src.cli predict  --task classification --image bird.jpg
    python -m src.cli predict  --task colorization   --image gray.png --out colorized.png
    python -m src.cli predict  --task caption        --image bird.jpg
    python -m src.cli gradcam  --split val
    python -m src.cli tune     --config configs/tuning_v3.yaml --strategy optuna
    python -m src.cli export-runs --uri sqlite:///mlflow.db                   # MLflow runs -> CSV/Markdown
    python -m src.cli app                                                     # local web demo of all three tasks
    python -m src.cli routes                                                  # what runs for each command

Each command runs the task's own module (listed by `routes`), so every option of
that module works here too: options this CLI does not define are passed through
unchanged, and `--help` after the task shows the module's own help. Defaults
point at the final models, so inference needs only --image. `--dry-run` prints
the module call instead of running it.
"""

import argparse
import runpy
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

FINAL = {
    "classifier": "checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt",
    "captioner": "checkpoints/captioning/transformer_resnet18/best_model.pt",
}

TASK_ALIASES = {
    "classification": "classification", "cls": "classification", "classify": "classification",
    "colorization": "colorization", "color": "colorization", "colorize": "colorization",
    "captioning": "captioning", "caption": "captioning", "captions": "captioning",
}


@dataclass(frozen=True)
class Route:
    """One runnable entry point: a module, fixed leading arguments and default options."""

    module: str
    summary: str
    prefix: Tuple[str, ...] = ()
    defaults: Dict[str, str] = field(default_factory=dict)

    def argv(self, passthrough: Sequence[str]) -> List[str]:
        args = list(self.prefix) + list(passthrough)
        given = {a.split("=", 1)[0] for a in passthrough if a.startswith("--")}
        if "--help" not in given and "-h" not in passthrough:
            for flag, value in self.defaults.items():
                if flag not in given:
                    args += [flag, value]
        return args


# (command, task, model) -> Route.  task/model are None when they don't apply.
ROUTES: Dict[Tuple[str, Optional[str], Optional[str]], Route] = {
    ("train", "classification", "resnet18"): Route(
        "src.training.train_resnet18_enhanced", "ImageNet ResNet18 fine-tuning (final classifier recipe)",
        defaults={"--config": "configs/transfer_strong_regularization.yaml", "--mode": "finetune"}),
    ("train", "classification", "scratch"): Route(
        "src.training.train_scratch_v3", "Scratch CNN V3 trained from random weights (baseline encoder)"),
    ("train", "colorization", "regression"): Route(
        "src.training.train_colorization", "U-Net on the trained ResNet18, Lab chroma regression"),
    ("train", "colorization", "bins"): Route(
        "src.training.train_colorization_bins", "U-Net on the trained ResNet18, 313 Lab color bins"),
    ("train", "captioning", None): Route(
        "src.training.train_captioning", "Frozen encoder + Transformer/LSTM decoder, cross-entropy then SCST"),
    ("evaluate", "classification", "resnet18"): Route(
        "src.evaluation.evaluate_enhanced_resnet18", "Test metrics, predictions and diagnostics of the final classifier",
        defaults={"--checkpoint": FINAL["classifier"]}),
    ("evaluate", "classification", "all"): Route(
        "src.evaluation.run_evaluation", "Benchmark table of every classifier checkpoint on the same split"),
    ("evaluate", "colorization", None): Route(
        "src.evaluation.final_colorization", "PSNR, MAE, SSIM, Delta E of the final colorizer on the test set",
        prefix=("test",)),
    ("evaluate", "captioning", None): Route(
        "src.evaluation.evaluate_captioning", "BLEU, METEOR, ROUGE-L, CIDEr-D and diversity of a captioner",
        defaults={"--checkpoint": FINAL["captioner"]}),
    ("predict", "classification", None): Route(
        "src.inference.classifier", "Top-5 species for a photo", defaults={"--checkpoint": FINAL["classifier"]}),
    ("predict", "colorization", None): Route(
        "src.evaluation.final_colorization", "Colorize a grayscale photo", prefix=("infer",)),
    ("predict", "captioning", None): Route(
        "src.inference.captioner", "Caption a photo", defaults={"--checkpoint": FINAL["captioner"]}),
    ("gradcam", None, None): Route(
        "src.visualization.gradcam_report", "Grad-CAM for a photo or for correct/wrong cases of a split",
        defaults={"--checkpoint": FINAL["classifier"]}),
    ("tune", None, None): Route(
        "src.training.tune", "Grid Search, Random Search or Optuna on a tuning config"),
    ("compare-tuning", None, None): Route(
        "src.training.compare_tuning", "Tables and figures comparing the tuning methods"),
    ("eda", None, None): Route("src.data.eda", "Exploratory data analysis figures and tables"),
    ("export-runs", None, None): Route(
        "src.utils.export_runs", "Export tracked MLflow runs to a CSV and Markdown table"),
    ("app", None, None): Route(
        "src.app.server", "Local web demo: species + Grad-CAM, colorization and caption for one photo"),
}

TASK_COMMANDS = ("train", "evaluate", "predict")
# (command, task) -> allowed --model values; the first one is the default
MODELS = {
    ("train", "classification"): ("resnet18", "scratch"),
    ("train", "colorization"): ("regression", "bins"),
    ("evaluate", "classification"): ("resnet18", "all"),
}


def resolve(command: str, task: Optional[str], model: Optional[str], passthrough: Sequence[str]):
    """Pick the route for a command and fill in derived defaults. Returns (route, argv)."""
    if command in TASK_COMMANDS:
        if task is None:
            raise SystemExit(f"error: '{command}' needs --task (classification, colorization or captioning)")
        task = TASK_ALIASES[task]
        choices = MODELS.get((command, task))
        if choices:
            model = model or choices[0]
            if model not in choices:
                raise SystemExit(f"error: --model for {command} {task} must be one of {', '.join(choices)}")
        else:
            model = None
        key = (command, task, model)
    else:
        key = (command, None, None)

    route = ROUTES[key]
    argv = route.argv(passthrough)
    if command in ("predict", "evaluate") and task == "colorization" and "--out" not in argv and \
            not any(a in ("-h", "--help") for a in argv):
        argv += ["--out", _colorization_out(command, argv)]
    return route, argv


def _colorization_out(command, argv):
    if command == "predict" and "--image" in argv:
        image = Path(argv[argv.index("--image") + 1])
        return str(image.with_name(f"{image.stem}_colorized.png"))
    return f"outputs/colorization/test_{datetime.now():%Y%m%d_%H%M%S}"


def run(route: Route, argv: List[str]):
    """Run the route's module as if called with `python -m module argv`."""
    saved = sys.argv
    sys.argv = [route.module] + argv
    try:
        runpy.run_module(route.module, run_name="__main__", alter_sys=True)
    finally:
        sys.argv = saved


def print_routes():
    print(f"{'command':16s}{'task':16s}{'model':12s}module")
    for (command, task, model), route in ROUTES.items():
        print(f"{command:16s}{task or '-':16s}{model or '-':12s}{route.module}"
              f"{' ' + ' '.join(route.prefix) if route.prefix else ''}")
        print(f"{'':44s}{route.summary}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.cli", allow_abbrev=False, description=__doc__.split("\n\n")[0].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Options not listed here go to the task's module; see `python -m src.cli routes`.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    for command in TASK_COMMANDS:
        # allow_abbrev=False: a module option such as --mode must never be read as our --model
        sub = commands.add_parser(command, help=f"{command} a model", add_help=False, allow_abbrev=False)
        sub.add_argument("--task", choices=sorted(TASK_ALIASES), metavar="TASK",
                         help="classification | colorization | captioning")
        if command in ("train", "evaluate"):
            sub.add_argument("--model", default=None,
                             help="train classification: resnet18 (default) | scratch; "
                                  "train colorization: regression (default) | bins; "
                                  "evaluate classification: resnet18 (default) | all")
        sub.add_argument("--dry-run", action="store_true", help="print the module call and stop")

    for command in ("gradcam", "tune", "compare-tuning", "eda", "export-runs", "app"):
        sub = commands.add_parser(command, help=ROUTES[(command, None, None)].summary, add_help=False,
                                  allow_abbrev=False)
        sub.add_argument("--dry-run", action="store_true", help="print the module call and stop")
    commands.add_parser("routes", help="list what each command runs")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return None

    args, passthrough = parser.parse_known_args(argv)
    if args.command == "routes":
        print_routes()
        return None

    route, module_argv = resolve(args.command, getattr(args, "task", None),
                                 getattr(args, "model", None), passthrough)
    if args.dry_run:
        print(f"python -m {route.module} {' '.join(module_argv)}".rstrip())
        return route, module_argv
    run(route, module_argv)
    return route, module_argv


if __name__ == "__main__":
    main()
