<div align="center">

# From Pixels to Language

**One visual encoder, three tasks: bird species classification, grayscale colorization and image captioning on CUB-200-2011**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![MLflow](https://img.shields.io/badge/MLflow-tracked-0194E2?logo=mlflow&logoColor=white)](#experiment-tracking) [![Tests](https://img.shields.io/badge/tests-383%20passed-2ea44f?logo=pytest&logoColor=white)](#tests) [![Dataset](https://img.shields.io/badge/dataset-CUB--200--2011-8250df)](https://www.vision.caltech.edu/datasets/cub_200_2011/) [![Report](https://img.shields.io/badge/report-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](Team4_Final_Report.pdf) [![Models](https://img.shields.io/badge/models-Google%20Drive-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1w8UM3lrmZ6xB8jeUgBMRq7DdOHkYRWJ8)

CSE 485 / CSE 488 Deep Learning · Ain Shams University, Faculty of Engineering · **Team 4**

[Results](#results) · [Quick start](#quick-start) · [Trained models](#trained-models) · [Web demo](#web-demo) · [Command line](#command-line) · [Documentation](#documentation) · [Report](Team4_Final_Report.pdf)

</div>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img alt="Architecture: a bird photo goes through a shared ResNet18 encoder, which feeds a classification head, two colorization U-Net decoders and a Transformer caption decoder. Scratch CNN V3 is a drop-in from-scratch baseline." src="docs/assets/architecture-light.svg" width="100%">
</picture>

A convolutional encoder is first trained to recognise 200 bird species. The same encoder then becomes the
visual backbone of two generative models: one restores the colours of a grayscale photo, the other writes a
sentence describing the bird. What the encoder learns in the first task carries into the next two.

## Results

All scores are on the official CUB-200-2011 test split (5,794 images), which is used only after a model is chosen on validation.

| Task | Final model | Test result |
| :--- | :--- | :--- |
| **Classification** | ResNet18, full image, stronger regularization | **79.62%** top-1 · 79.59% macro-F1 · 95.37% top-5 |
| &nbsp;&nbsp;↳ no boxes needed | Same model + automatic bird crop | **80.93%** top-1 · 80.86% macro-F1 |
| &nbsp;&nbsp;↳ with bird boxes | 30% full-image + 70% box-crop ResNet18 (multi-crop TTA) | **82.72%** top-1 · 82.64% macro-F1 · 95.88% top-5 |
| &nbsp;&nbsp;↳ from scratch (baseline) | Scratch CNN V3 (SE-ResNet-18-D), no pre-training | **67.98%** top-1 (68.62% with flip TTA) |
| **Colorization** | 60% regression U-Net + 40% colour-bin U-Net | **24.65 dB** PSNR · 0.0446 MAE · 0.937 SSIM · 13.28 ΔE |
| **Captioning** | Frozen ResNet18 + Transformer decoder, SCST | **0.791** CIDEr-D · 0.680 BLEU-4 · 0.400 METEOR · 0.754 ROUGE-L |

<p align="center">
  <img alt="Four test images, each shown with its Grad-CAM heatmap, grayscale input, colorized output, predicted species, generated caption and a human reference caption" src="docs/assets/showcase.jpg" width="100%">
  <br><sub>Outputs of the final models on test images: Grad-CAM for the predicted class, the colorization of the grayscale photo, and the generated caption next to one of the ten human captions.</sub>
</p>

Every experiment, including the ones that did not work, is in the [report](Team4_Final_Report.pdf) and the [documentation](#documentation).

## Quick start

```bash
git clone https://github.com/monzerelfeky/deep-learning-project.git
cd deep-learning-project
python -m venv .venv
source .venv/bin/activate                                # Windows: .venv\Scripts\activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

python -m src.cli app                                    # web demo on http://127.0.0.1:7860
python -m src.cli predict --task captioning --image bird.jpg
```

> [!NOTE]
> The trained checkpoints are not stored in Git. Download them from [Google Drive](https://drive.google.com/drive/folders/1w8UM3lrmZ6xB8jeUgBMRq7DdOHkYRWJ8) and place them at the paths listed under [Trained models](#trained-models).

## Web demo

<p align="center">
  <img alt="The local web demo after analysing a Baltimore Oriole: top-5 species, Grad-CAM heatmap, grayscale and colorized images, and the generated caption" src="docs/assets/web-demo.jpg" width="88%">
</p>

```bash
python -m src.cli app                                    # opens http://127.0.0.1:7860 in the browser
python -m src.cli app --port 8000 --no-browser --device cpu
```

Drop a bird photo on the page and press **Analyse**. One request runs all three tasks on the shared encoder:
the top-5 species with a Grad-CAM heatmap, the grayscale input next to its colorized version, and the
generated caption. Tick *Zoom in on the bird first* to use the automatic crop.

The demo runs locally and uses only the Python standard library, so nothing extra is installed. A task whose checkpoint is missing is shown as unavailable while the other panels keep working.

## Setup

Tested with Python 3.12 and PyTorch 2.5.1 + CUDA 12.1, on Windows 11 (RTX 3060 Laptop, 6 GB) and on Kaggle T4 GPUs.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1      Linux/macOS: source .venv/bin/activate

# 1. PyTorch for your hardware (CUDA 12.1 shown; see pytorch.org for CPU or other CUDA versions)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
# 2. Everything else
pip install -r requirements.txt
```

| Requirement | Details |
| :--- | :--- |
| **Dataset** | Downloaded automatically from Hugging Face on first use (`Multimodal-Fatima/CUB_train`, `Multimodal-Fatima/CUB_test`, about 1.1 GB) at the revisions pinned in `configs/data.yaml`. No manual step. |
| **Java** *(optional)* | Only needed for the METEOR caption metric. Without Java, METEOR is skipped and all other metrics run. |
| **Offline use** | After the first download, set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` to skip network checks. |

## Trained models

> [!IMPORTANT]
> **Download the trained models:** [Google Drive folder](https://drive.google.com/drive/folders/1w8UM3lrmZ6xB8jeUgBMRq7DdOHkYRWJ8)
>
> Extract the archives and place each file at its path in the table below, under `checkpoints/` in the repository root. Every command then works without extra options.

Checkpoints are too large for Git, so they are kept outside the repository at the paths below, relative to
the repository root. These are the defaults the CLI loads.
[docs/checkpoints.md](docs/checkpoints.md) documents every checkpoint: how it was trained, the epoch it was
selected at, its validation and test scores, what the file contains and which command uses it.

| Model | Path |
| :--- | :--- |
| Final classifier and shared encoder (ResNet18) | `checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt` |
| Box-crop ResNet18 (ensemble member) | `checkpoints/resnet18/resnet18_enhanced_bbox/best_model.pt` |
| Scratch CNN V3 (from-scratch encoder) | `checkpoints/scratch_cnn_v3/scratch_v3_final/best_model.pt` |
| Colorization, regression U-Net | `checkpoints/colorization/COL_EXP_04_frozen_combined_full_recovery/best_model.pt` |
| Colorization, colour-bin U-Net | `checkpoints/colorization_bins/COL_EXP_07A_bins_unweighted/best_delta_e.pt` |
| Captioning, Transformer on ResNet18 | `checkpoints/captioning/transformer_resnet18/best_model.pt` |

## Command line

Every task is trained, evaluated and used through one entry point:

```
python -m src.cli <command> --task <classification | colorization | captioning> [options]
```

| Command | What it does |
| :--- | :--- |
| `predict` | Inference on your own image(s). Defaults to the final models, so only `--image` is needed. |
| `train` | Trains a model. `--model` picks the variant. |
| `evaluate` | Scores a trained model on the test (or validation) split. |
| `gradcam` | Grad-CAM heatmaps for a photo, or for correct and wrong predictions of a split. |
| `tune` / `compare-tuning` | Grid Search, Random Search, Optuna, and their comparison. |
| `eda` | Exploratory data analysis figures and tables. |
| `export-runs` | Exports tracked MLflow runs to `outputs/tracking/` (CSV and Markdown). |
| `app` | Local web demo: species + Grad-CAM, colorization and caption for one photo. |
| `routes` | Lists the module behind every command. |

> [!TIP]
> The CLI hands each command to the task's own module, so all of that module's options work too:
> `python -m src.cli train --task captioning --help` shows them. Add `--dry-run` to print the module call
> without running it. Short task names work: `cls`, `color`, `caption`.

### Inference

```bash
python -m src.cli predict --task classification --image bird.jpg                # top-5 species
python -m src.cli predict --task classification --image bird.jpg --auto-crop    # zoom in on the bird first
python -m src.cli predict --task colorization   --image gray.png                # writes gray_colorized.png
python -m src.cli predict --task captioning     --image bird.jpg                # one sentence
python -m src.cli gradcam --image bird.jpg                                      # where the classifier looks
```

Use another checkpoint with `--checkpoint PATH`, and run on a CPU with `--device cpu`.
The ensemble that needs human-drawn bird boxes has its own script: `python -m src.inference.ensemble --image bird.jpg --bbox X Y W H`.

### Training (reproduce the final models)

```bash
# Task 1.2  Classification
python -m src.cli train --task classification --model scratch                    # Scratch CNN V3, ~45 min on a laptop GPU
python -m src.cli train --task classification --model resnet18 \
    --config configs/transfer_strong_regularization.yaml --run-name strong_reg    # final classifier / encoder
python -m src.cli train --task classification --model resnet18 \
    --config configs/transfer_bbox.yaml --run-name bbox                           # ensemble member (bird boxes)

# Task 2.1  Colorization (uses the trained ResNet18 encoder)
python -m src.cli train --task colorization --model regression --run-name frozen_l1 \
    --mode frozen --epochs 30 --image-size 256 --batch-size 16 --decoder-lr 0.0003
python -m src.cli train --task colorization --model regression --run-name combined_loss \
    --mode frozen --init-checkpoint checkpoints/colorization/frozen_l1/best_model.pt \
    --perceptual-weight 0.1 --ssim-weight 0.1 --decoder-lr 0.0001 --epochs 50 --image-size 256 --batch-size 16
python -m src.cli train --task colorization --model bins --run-name bins_unweighted \
    --mode frozen --epochs 30 --image-size 256 --batch-size 16 --rebalancing off --temperature 0.38 --decoder-lr 0.0003

# Task 2.2  Captioning (frozen encoder; cross-entropy, then SCST, decoding chosen on validation)
python -m src.cli train --task captioning --run-name transformer_resnet18 \
    --set encoder.checkpoint=checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt
python -m src.cli train --task captioning --run-name lstm_resnet18 \
    --set decoder.type=lstm encoder.checkpoint=checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt
```

Hyperparameters live in `configs/*.yaml`; `--set key=value` overrides one without editing the file
(Scratch CNN V3 and captioning).

### Evaluation

```bash
python -m src.cli evaluate --task classification --out outputs/final_evaluation/resnet18   # metrics, confusion matrix
python -m src.cli evaluate --task classification --model all                                # all classifiers, same split
python -m src.cli evaluate --task colorization                                              # PSNR, MAE, SSIM, ΔE
python -m src.cli evaluate --task captioning                                                # BLEU, METEOR, ROUGE-L, CIDEr-D
python -m src.evaluation.auto_crop --split test                                             # automatic-crop classifier
python -m src.cli gradcam --split val --num-correct 3 --num-wrong 3                         # right vs wrong, explained
```

### Data analysis and tuning

```bash
python -m src.cli eda --out outputs/eda --fetch-cub-meta                     # all EDA figures and outputs/eda/summary.json
python -m src.cli tune --config configs/tuning_v3.yaml --strategy optuna     # or grid, random, current
python -m src.cli compare-tuning --config configs/tuning_v3.yaml             # time, trials, best score per method
```

### Experiment tracking

Every training run is logged to MLflow with its hyperparameters and per-epoch metrics.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db       # classification and captioning runs
mlflow ui                                               # colorization runs in ./mlruns
python -m src.cli export-runs                           # runs table -> outputs/tracking/
python -m src.cli export-runs --uri file:./mlruns       # colorization store
```

### Tests

```bash
python -m pytest tests/ -m "not integration"     # offline unit tests, about a minute
python -m pytest tests/                           # also the tests that download the dataset
```

## Data split

- Official CUB split: 5,994 train and 5,794 test images. The **test set is used only for final evaluation**.
- Validation is a stratified 10% of the training set (seed 42), saved in `configs/split_indices.json`.
- 3 training photos that are copies of test photos are removed (`configs/data.yaml`), which leaves
  **5,393 train / 598 validation / 5,794 test** for every model.

## Repository layout

```
├── configs/            One YAML per experiment family; split indices, class names, pinned dataset revisions
├── src/
│   ├── cli.py          The command line above
│   ├── data/           Dataset loading, split, preprocessing, augmentation, captions, colorization pairs, EDA
│   ├── models/         Encoders (Scratch CNN V1–V3, ResNet18), classifier, colorization U-Nets, caption decoders
│   ├── training/       Training loops per task, SCST, MixUp/CutMix, EMA, Grid/Random/Optuna tuning
│   ├── evaluation/     Metrics per task, test evaluations, benchmarks, automatic crop, error analysis
│   ├── inference/      classifier.py, captioner.py and ensemble.py (image in, answer out)
│   ├── visualization/  Grad-CAM, training curves, colorization and caption figures
│   ├── app/            Local web demo (server.py + index.html)
│   └── utils/          MLflow tracking
├── tests/              Unit and integration tests (pytest)
├── notebooks/          EDA experiments only (not part of the final code)
├── outputs/            Committed figures, metrics and logs; large files are not committed
├── assets/             Fixed colour-bin centres (313 Lab ab bins) for the colour-bin decoder
├── docs/               Write-ups per task (below) and README figures
├── requirements.txt
└── Team4_Final_Report.pdf
```

<details>
<summary>Single-purpose modules without a CLI command</summary>
<br>

- `python -m src.data.estimate_color_prior`: colour prior for the colour-bin decoder.
- `python -m src.training.compare_transfer` and `python -m src.training.plot_scratch_results`: Milestone 1 comparison figures.
- `src/training/tuning_runner.py`: the Milestone 1 tuning loop (`run_project_tuning`, written for Colab); its results are in `outputs/results/`.
- `configs/best_ensemble.json`: weights of the box ensemble used by `src/inference/ensemble.py`.

</details>

## Documentation

| Document | Contents |
| :--- | :--- |
| [Team4_Final_Report.pdf](Team4_Final_Report.pdf) | **The final project report**: every phase, experiment, failure and result |
| [docs/eda_findings.md](docs/eda_findings.md) | EDA findings, caption cleaning, augmentation choices, error analysis |
| [docs/scratch_cnn_experiments.md](docs/scratch_cnn_experiments.md) | Scratch CNN V1 → V3: every architecture and what changed |
| [docs/CLASSIFICATION_README.md](docs/CLASSIFICATION_README.md) | ResNet18 transfer learning, ensemble and automatic crop |
| [docs/tuning.md](docs/tuning.md) | Grid Search vs Random Search vs Optuna, with time and repeats |
| [docs/evaluation_and_gradcam.md](docs/evaluation_and_gradcam.md) | Classification metrics, benchmark table and Grad-CAM |
| [docs/colorization.md](docs/colorization.md) | Colorization models, final ensemble and DDColor comparison |
| [docs/captioning.md](docs/captioning.md) | Captioning design, results and the template-collapse analysis |
| [docs/benchmarking.md](docs/benchmarking.md) | Every final model against published results and pretrained models |
| [docs/checkpoints.md](docs/checkpoints.md) | Every trained checkpoint: recipe, selected epoch, scores, contents, how to load it |

## Team 4

| Name | ID |
| :--- | :--- |
| Abdelrahman Adel | 23P0144 |
| Monzer Mahmoud | 23P0122 |
| Omar Ayman | 23P0244 |
| Ali Moataz | 23P0280 |
| Loay Mahmoud | 23P0419 |
| Omar Osama | 2300090 |

**Instructors:** Dr. Mahmoud Khalil, Eng. Seif Yasser

## Acknowledgements

- C. Wah, S. Branson, P. Welinder, P. Perona and S. Belongie, *The Caltech-UCSD Birds-200-2011 Dataset*, Caltech, 2011.
- S. Reed, Z. Akata, H. Lee and B. Schiele, *Learning Deep Representations of Fine-Grained Visual Descriptions*, CVPR 2016 (the ten captions per image).
- Images in the figures above are from the CUB-200-2011 test split; all outputs are produced by the final models in this repository.
