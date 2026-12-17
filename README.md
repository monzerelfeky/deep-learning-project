# From Pixels to Language — CUB-200-2011

**CSE 485 / CSE 488 Deep Learning · Ain Shams University, Faculty of Engineering · Team 4**

One convolutional encoder, trained for bird species classification, is reused as the visual backbone for two
generative tasks: colorizing grayscale photos and writing a sentence that describes the bird.

```mermaid
flowchart TB
    IMG(["CUB-200-2011 photo"])

    subgraph ENC["Phase 1 · shared visual encoder"]
        direction LR
        RES["<b>ResNet18</b><br/>ImageNet → fine-tuned on CUB<br/>final encoder"]
        SCR["<b>Scratch CNN V3</b><br/>SE-ResNet-18-D, random init<br/>from-scratch baseline"]
    end

    subgraph HEADS["Task heads"]
        direction LR
        COL["<b>Colorization</b><br/>regression + colour-bin U-Nets<br/>60/40 Lab chroma blend"]
        CLS["<b>Classification</b><br/>pool → dropout → linear 512→200"]
        CAP["<b>Captioning</b><br/>7×7×512 grid → Transformer decoder<br/>cross-entropy, then SCST"]
    end

    IMG --> RES
    SCR -. "drop-in alternative<br/>67.98% top-1" .- RES
    RES -- "frozen + skip features" --> COL
    RES -- "fine-tuned" --> CLS
    RES -- "frozen grid features" --> CAP

    COL --> O2(["Colorized photo<br/><b>24.65 dB</b> PSNR · ΔE 13.28"])
    CLS --> O1(["Species + top-5<br/><b>79.62%</b> top-1"])
    CAP --> O3(["Caption<br/><b>0.791</b> CIDEr-D"])

    classDef enc fill:#e8eef8,stroke:#1f3864,stroke-width:2px,color:#0f1f3d
    classDef base fill:#f3f4f6,stroke:#6b7280,stroke-dasharray:4 3,color:#1f2937
    classDef cls fill:#eff6ff,stroke:#1d4ed8,color:#1e3a8a
    classDef col fill:#fff7ed,stroke:#c2410c,color:#7c2d12
    classDef cap fill:#ecfdf5,stroke:#047857,color:#064e3b
    classDef io fill:#ffffff,stroke:#6b7280,color:#111827
    class RES enc
    class SCR base
    class CLS cls
    class COL col
    class CAP cap
    class IMG,O1,O2,O3 io
    style ENC fill:#fafbfd,stroke:#c7cedb
    style HEADS fill:#fafbfd,stroke:#c7cedb
```

## Results (official CUB test split, 5,794 images)

| Task | Final model | Test result |
| --- | --- | --- |
| Classification, standalone | ResNet18, full image, stronger regularization | **79.62%** top-1 · 79.59% macro-F1 · 95.37% top-5 |
| Classification, no boxes needed | Same model + automatic bird crop | **80.93%** top-1 · 80.86% macro-F1 |
| Classification, with bird boxes | 30% full-image + 70% box-crop ResNet18 (multi-crop TTA) | **82.72%** top-1 · 82.64% macro-F1 · 95.88% top-5 |
| Classification from scratch (baseline) | Scratch CNN V3 (SE-ResNet-18-D), no pre-training | **67.98%** top-1 (68.62% with flip TTA) |
| Colorization | 60% regression U-Net + 40% color-bin U-Net | **24.65 dB** PSNR · 0.0446 MAE · 0.937 SSIM · 13.28 ΔE |
| Captioning | Frozen ResNet18 + Transformer decoder, SCST | **0.791** CIDEr-D · 0.680 BLEU-4 · 0.400 METEOR · 0.754 ROUGE-L |

Details, every experiment and what did not work: see [Documentation](#documentation).

## 1. Setup

Tested with Python 3.12, PyTorch 2.5.1 + CUDA 12.1 on Windows 11 (RTX 3060 Laptop, 6 GB) and on Kaggle T4 GPUs.

```bash
git clone https://github.com/monzerelfeky/deep-learning-project.git
cd deep-learning-project
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1      Linux/macOS: source .venv/bin/activate

# 1. PyTorch for your hardware (CUDA 12.1 shown; see pytorch.org for CPU or other CUDA versions)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
# 2. Everything else
pip install -r requirements.txt
```

- **Dataset:** downloaded automatically from Hugging Face on first use (`Multimodal-Fatima/CUB_train`,
  `Multimodal-Fatima/CUB_test`, about 1.1 GB) at the revisions pinned in `configs/data.yaml`. No manual step.
- **Java** (optional): only for the METEOR caption metric. Without Java, METEOR is skipped and all other metrics run.
- **Offline use:** after the first download, set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` to skip network checks.

## 2. Trained models

Checkpoints are too large for Git, so they are kept outside the repository at the paths below
(relative to the repository root). These are the defaults the CLI loads.
[docs/checkpoints.md](docs/checkpoints.md) documents every checkpoint: how it was trained, the
epoch it was selected at, its validation and test scores, what the file contains and which
command uses it.

| Model | Path |
| --- | --- |
| Final classifier and shared encoder (ResNet18) | `checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt` |
| Box-crop ResNet18 (ensemble member) | `checkpoints/resnet18/resnet18_enhanced_bbox/best_model.pt` |
| Scratch CNN V3 (from-scratch encoder) | `checkpoints/scratch_cnn_v3/scratch_v3_final/best_model.pt` |
| Colorization, regression U-Net | `checkpoints/colorization/COL_EXP_04_frozen_combined_full_recovery/best_model.pt` |
| Colorization, color-bin U-Net | `checkpoints/colorization_bins/COL_EXP_07A_bins_unweighted/best_delta_e.pt` |
| Captioning, Transformer on ResNet18 | `checkpoints/captioning/transformer_resnet18/best_model.pt` |

## 3. Command line

Every task is trained, evaluated and used through one entry point:

```
python -m src.cli <command> --task <classification | colorization | captioning> [options]
```

| Command | What it does |
| --- | --- |
| `predict` | Inference on your own image(s). Defaults to the final models, so only `--image` is needed. |
| `train` | Trains a model. `--model` picks the variant (see below). |
| `evaluate` | Scores a trained model on the test (or validation) split. |
| `gradcam` | Grad-CAM heatmaps for a photo, or for correct and wrong predictions of a split. |
| `tune` / `compare-tuning` | Grid Search, Random Search, Optuna, and their comparison. |
| `eda` | Exploratory data analysis figures and tables. |
| `export-runs` | Export tracked MLflow runs to `outputs/tracking/` (CSV and Markdown). |
| `app` | Local web page: upload a photo, see species + Grad-CAM, colorization and caption together. |
| `routes` | Lists the module behind every command. |

The CLI hands each command to the task's own module, so all of that module's options work too:
`python -m src.cli train --task captioning --help` shows them. Add `--dry-run` to print the module call
without running it. Short task names work: `cls`, `color`, `caption`.

### 3.1 Inference

```bash
python -m src.cli predict --task classification --image bird.jpg                # top-5 species
python -m src.cli predict --task classification --image bird.jpg --auto-crop    # zoom in on the bird first
python -m src.cli predict --task colorization   --image gray.png                # writes gray_colorized.png
python -m src.cli predict --task captioning     --image bird.jpg                # one sentence
python -m src.cli gradcam --image bird.jpg                                      # where the classifier looks
```

Use another checkpoint with `--checkpoint PATH`, and run on a CPU with `--device cpu`.
The ensemble that needs human-drawn bird boxes has its own script: `python -m src.inference.ensemble --image bird.jpg --bbox X Y W H`.

### Web demo

```bash
python -m src.cli app                 # opens http://127.0.0.1:7860 in the browser
python -m src.cli app --port 8000 --no-browser --device cpu
```

Drop a bird photo on the page and press **Analyse**. One request runs all three tasks on the shared encoder:
the top-5 species with a Grad-CAM heatmap, the grayscale input next to its colorized version, and the
generated caption. Tick *Zoom in on the bird first* to use the automatic crop. The page runs locally and
uses only the Python standard library, so nothing extra is installed. A task whose checkpoint is missing
is shown as unavailable; the other panels still work (colorization needs both checkpoints from section 2).

### 3.2 Training (reproduce the final models)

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
(Scratch CNN V3 and captioning). Every run is logged to MLflow: `mlflow ui --backend-store-uri sqlite:///mlflow.db`
shows the classification and captioning runs, and `mlflow ui` the colorization runs in `./mlruns`.

### 3.3 Evaluation

```bash
python -m src.cli evaluate --task classification --out outputs/final_evaluation/resnet18   # metrics, confusion matrix
python -m src.cli evaluate --task classification --model all                                # all classifiers, same split
python -m src.cli evaluate --task colorization                                              # PSNR, MAE, SSIM, ΔE
python -m src.cli evaluate --task captioning                                                # BLEU, METEOR, ROUGE-L, CIDEr-D
python -m src.evaluation.auto_crop --split test                                             # automatic-crop classifier
python -m src.cli gradcam --split val --num-correct 3 --num-wrong 3                         # right vs wrong, explained
```

The test split is scored only after a model is chosen on validation; tuning never sees it.

### 3.4 Data analysis and tuning

```bash
python -m src.cli eda --out outputs/eda --fetch-cub-meta            # all EDA figures and outputs/eda/summary.json
python -m src.cli tune --config configs/tuning_v3.yaml --strategy optuna    # or grid, random, current
python -m src.cli compare-tuning --config configs/tuning_v3.yaml            # time, trials, best score per method
python -m src.cli export-runs                                              # MLflow runs table -> outputs/tracking/
python -m src.cli export-runs --uri file:./mlruns                          # colorization store
```

### 3.5 Tests

```bash
python -m pytest tests/ -m "not integration"     # offline unit tests, about a minute
python -m pytest tests/                           # also the tests that download the dataset
```

## 4. Data split

- Official CUB split: 5,994 train and 5,794 test images. The **test set is used only for final evaluation**.
- Validation is a stratified 10% of the training set (seed 42), saved in `configs/split_indices.json`.
- 3 training photos that are copies of test photos are removed (`configs/data.yaml`), which leaves
  **5,393 train / 598 validation / 5,794 test** for every model.

## 5. Repository layout

```
assets/             Fixed colour-bin centres (313 Lab ab bins) for the colour-bin decoder
configs/            One YAML per experiment family; split indices, class names, pinned dataset revisions,
                    best_ensemble.json (the box ensemble)
docs/               Write-ups per task (below)
notebooks/          EDA experiments only (not part of the final code, spec 5.4)
outputs/            Committed figures, metrics and logs; large files are not committed
src/
├── cli.py          The command line above
├── data/           Dataset loading, split, preprocessing, augmentation, captions, colorization pairs, EDA
├── models/         Encoders (scratch CNN V1–V3, ResNet18), classifier, colorization U-Nets, caption decoders,
│                   loading.py (rebuilds any checkpoint)
├── training/       Training loops per task, SCST, MixUp/CutMix, EMA, Grid/Random/Optuna tuning
├── evaluation/     Metrics per task, test evaluations, benchmark, automatic crop, error analysis
├── inference/      classifier.py, captioner.py and ensemble.py (image in, answer out)
├── app/            Local web demo (server.py + index.html), started with `python -m src.cli app`
├── visualization/  Grad-CAM, training curves, colorization and caption figures
└── utils/          MLflow tracking
tests/              Unit tests (pytest)
Team4_Final_Report.pdf  The final project report
```

Single-purpose modules that regenerate a result without a CLI command:
`python -m src.data.estimate_color_prior` (colour prior for the colour-bin decoder),
`python -m src.training.compare_transfer` and `python -m src.training.plot_scratch_results`
(Milestone 1 comparison figures). `src/training/tuning_runner.py` is the Milestone 1 tuning loop
(`run_project_tuning`, written for Colab); its results are in `outputs/results/`.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/eda_findings.md](docs/eda_findings.md) | EDA findings, caption cleaning, augmentation choices, error analysis |
| [docs/scratch_cnn_experiments.md](docs/scratch_cnn_experiments.md) | Scratch CNN V1 → V3: every architecture and what changed |
| [docs/CLASSIFICATION_README.md](docs/CLASSIFICATION_README.md) | ResNet18 transfer learning, ensemble and automatic crop |
| [docs/tuning.md](docs/tuning.md) | Grid Search vs Random Search vs Optuna, with time and repeats |
| [docs/evaluation_and_gradcam.md](docs/evaluation_and_gradcam.md) | Classification metrics, benchmark table and Grad-CAM |
| [docs/colorization.md](docs/colorization.md) | Colorization models, final ensemble and DDColor comparison |
| [docs/captioning.md](docs/captioning.md) | Captioning design, results and the template-collapse analysis |
| [docs/benchmarking.md](docs/benchmarking.md) | Every final model against published results and pretrained models |
| [docs/checkpoints.md](docs/checkpoints.md) | Every trained checkpoint: recipe, selected epoch, scores, contents, how to load it |
| [Team4_Final_Report.pdf](Team4_Final_Report.pdf) | The final project report (PDF): every phase, experiment, failure and result |

## Team 4

Abdelrahman Adel (23P0144) · Monzer Mahmoud (23P0122) · Omar Ayman (23P0244) · Ali Moataz (23P0280) ·
Loay Mahmoud (23P0419) · Omar Osama (2300090)

Instructors: Dr. Mahmoud Khalil, Eng. Seif Yasser.
