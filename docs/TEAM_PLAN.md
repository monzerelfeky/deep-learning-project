# Team Plan: Remaining CODE Work (start now, deadline 18 Dec)

5 members, 5 coding tasks. **No task waits for another**: every shared interface is fixed below, so
everyone can start immediately and merge independently. Commit from your own account, small commits, often.

| Member | Task | Branch | Spec |
|---|---|---|---|
| **1** | Colorization: data + U-Net + training + inference | `feature/colorization` | Task 2.1 |
| **2** | Captioning: features + vocab + LSTM/Transformer decoder + beam search | `feature/captioning` | Task 2.2 |
| **3** | Hyperparameter tuning: Grid + Random + **Optuna** + comparison | `feature/optuna-tuning` | 5.8 |
| **4** | Metrics + benchmarking code for colorization and captioning (+ open-source baselines) | `feature/benchmarking` | 5.10, 5.11 |
| **5** | Unified CLI (train + predict for every task) + `requirements.txt` | `feature/cli` | 5.3 |

Owners: 1 ________ · 2 ________ · 3 ________ · 4 ________ · 5 ________

---

## Shared interfaces (use exactly these, so nobody blocks anybody)

**Encoders** (already trained, both output the same shape `[B, 512, 7, 7]`, input `[B, 3, 224, 224]`):

```python
# Scratch V3
from src.training.train_scratch_v3 import load_trained_model
model, _ = load_trained_model("checkpoints/scratch_cnn_v3/scratch_v3_final/best_model.pt", device)
encoder = model.encoder               # encoder.forward_pyramid(x) -> 56², 28², 14², 7² feature maps

# ResNet18 (default backbone for Milestone 2): checkpoint from Drive
# checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt   (see docs/CLASSIFICATION_README.md)
# pyramid levels = encoder.backbone[4], [5], [6], [7]  (layer1..layer4)
```

**Task API**: Members 1 and 2 must expose these two functions. Member 5's CLI calls them:

```python
# src/colorization/api.py   and   src/captioning/api.py
def train(config_path: str, overrides: list[str] | None = None) -> dict: ...      # returns final val metrics
def predict(checkpoint_path: str, image_path: str, output_path: str | None = None, **kwargs): ...
#   colorization -> returns PIL.Image (and saves it if output_path); captioning -> returns str (kwargs: beam_size)
```

**Metrics**: Member 4 writes them. Members 1 and 2 import them (use a temporary local version until merged):

```python
# src/evaluation/colorization_metrics.py   (pred, target: float RGB tensors in [0,1], [B,3,H,W])
def colorization_metrics(pred_rgb, target_rgb) -> dict   # psnr, mae, ssim, colorfulness_pred, colorfulness_target
# src/evaluation/caption_metrics.py
def caption_metrics(hypotheses: list[str], references: list[list[str]]) -> dict   # bleu1-4, rouge_l, distinct_1, distinct_2, unique_pct
```

**Rules:** the same split for everything (`src.data.splitting.load_partitions`: 5,393 / 598 / 5,794).
Use validation for every decision, and the test set only for final numbers. Log every run to MLflow (`sqlite:///mlflow.db`).
Configs are YAML with `--set key=value` overrides (copy `load_config` from `src/training/train_scratch_v3.py`).
Checkpoints go to `checkpoints/<task>/<run>/` (git-ignored), outputs to `outputs/<task>/`.
On Windows: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`, ≤ 4 DataLoader workers, `channels_last` off.

---

## Member 1: Colorization (`src/colorization/`)

| # | File / work | Done when |
|---|---|---|
| 1 | `dataset.py`: `ColorizationDataset(hf_split, image_size=224, train=bool)` returns `(L_input [3,224,224], ab_target [2,224,224])`. Lab via `kornia.color.rgb_to_lab`; L repeated ×3 and normalized for the encoder; ab / 128 → [-1, 1]. **Skip the 9 grayscale images** in `configs/data.yaml → colorization_exclude`. Train augmentation: flip + RandomResizedCrop(scale 0.6-1) only, **no colour jitter**. | one batch loads; shapes right; a Lab → RGB round trip reproduces the image |
| 2 | `model.py`: `ColorizationUNet(encoder, freeze_encoder=True)`. Encoder pyramid (56/28/14/7) → 4 decoder blocks (upsample ×2 + concat skip + 2× conv-BN-ReLU) → 1×1 conv to 2 channels → `tanh` → upsample to 224. | forward `[2,3,224,224] → [2,2,224,224]` |
| 3 | `train.py` + `configs/colorization.yaml`: L1 loss, AdamW (encoder lr ×0.1 when unfrozen), cosine schedule, AMP, MLflow, best checkpoint on **val PSNR**, early-stop patience 5. | the baseline run finishes and logs to MLflow |
| 4 | Runs: (a) ResNet18 frozen **[baseline]**, (b) ResNet18 fine-tuned, (c) Scratch V3 backbone. 15-20 epochs each. | 3 runs in MLflow |
| 5 | `evaluate.py`: final test metrics (`colorization_metrics`) → `outputs/colorization/final_metrics.json`, plus the **grayscale-as-output baseline** score. `figures.py`: grids of grayscale / predicted / ground truth (best, median, worst PSNR), training curves. | json + figures exist |
| 6 | `api.py`: `train()`, `predict()` per the interface. `predict` works on any jpg/png. | `predict(ckpt, "bird.jpg", "out.png")` saves a coloured image |
| 7 | `tests/test_colorization.py`: dataset shapes, model shapes, Lab round trip. | `pytest` passes offline |

## Member 2: Captioning (`src/captioning/`)

| # | File / work | Done when |
|---|---|---|
| 1 | `features.py`: frozen encoder → precompute `[N, 49, 512]` fp16 per split, no augmentation → `outputs/captioning/features_<encoder>_<split>.pt`. Do ResNet18 first, then Scratch V3. | 3 feature files per encoder |
| 2 | `vocab.py` / `dataset.py`: captions from `src.data.captions.clean_captions`, vocabulary from **train only** with `build_vocabulary` (`MIN_FREQ=5`, `MAX_LEN=26`), saved as JSON. The dataset returns `(features, token_ids [26], length)` with one random caption per image per epoch. | vocab.json; a batch loads |
| 3 | `models.py`: (a) `AttentionLSTMDecoder` (Show, Attend and Tell: soft attention over the 49 regions, init h/c from mean feature) **[baseline]**; (b) `TransformerCaptionDecoder` (3 layers, d=512, 8 heads, causal mask, cross-attention to the regions). Same `forward(features, tokens) -> logits` signature. | both forward with the right shapes |
| 4 | `train.py` + `configs/captioning.yaml`: teacher forcing, cross-entropy (ignore `<pad>`), label smoothing 0.1, AdamW, grad clip, early stopping on **val BLEU-4**, MLflow. | the LSTM run finishes |
| 5 | `decode.py`: autoregressive `greedy_decode` and `beam_search(beam_size=3)`, stop at `<end>` / `MAX_LEN`. | non-empty captions for val images |
| 6 | Runs: LSTM vs Transformer (ResNet18 features); best decoder on Scratch V3 features; greedy vs beam. | runs in MLflow |
| 7 | `evaluate.py`: test metrics with **all cleaned captions as references** → `outputs/captioning/final_metrics.json`. `figures.py`: image + generated + 3 reference captions (good and bad), LSTM attention map per word, training curves. | json + figures |
| 8 | `api.py`: `train()`, `predict()` (image → encoder → decoder → string). `tests/test_captioning.py`. | `predict(ckpt, "bird.jpg")` returns a caption; tests pass |

## Member 3: Tuning, Grid vs Random vs Optuna (`src/training/`)

| # | File / work | Done when |
|---|---|---|
| 1 | `train_scratch_v3.py`: add a `train.evaluate_test` option (default `true`). When `false`, skip the test evaluation and return `{"best_val_macro_f1", "best_epoch", "history"}`. Add an optional `epoch_callback(epoch, val_macro_f1)` argument to `main()`, used for Optuna pruning. | existing tests still pass |
| 2 | `configs/tuning_v3.yaml`: model Scratch V3, **25-epoch proxy**, search space `optimizer.lr` ∈ [0.02, 0.12] log, `optimizer.weight_decay` ∈ [1e-4, 1e-3] log, `regularization.mix_prob` ∈ [0.2, 0.8]. Grid = {0.03, 0.08} × {2e-4, 6e-4} × {0.3, 0.7} (8 trials). Random = 8 trials. Optuna = 8 trials. | config loads |
| 3 | `optuna_search.py`: `TPESampler(seed=42)`, `MedianPruner(n_warmup_steps=8)`, `trial.report` / `should_prune` through `epoch_callback`, storage `sqlite:///optuna.db`, every trial also logged to MLflow (`cub200-tuning-v3`). | 8 Optuna trials completed or pruned |
| 4 | `tuning.py`: add `"optuna"` as a third strategy next to grid/random. All 3 run through the same function, the same seed and the same budget. Record per trial: params, best val macro-F1, epochs run, pruned yes/no, seconds. → `outputs/tuning_v3/<strategy>_trials.csv` | 3 CSVs |
| 5 | `compare_tuning.py`: table (best val macro-F1, #trials, #pruned, total time, best params per method) + figures: best-so-far vs trial, score vs time, Optuna `plot_param_importances` and `plot_optimization_history`. → `outputs/tuning_v3/` | table + figures |
| 6 | If time allows: retrain the best config for 200 epochs (`--run-name scratch_v3_tuned`) → tuned vs baseline. | |
| 7 | `tests/test_optuna_search.py` with a dummy objective (no data). Add `optuna` to `requirements.txt`. | tests pass |

GPU budget: about 24 trials × 5-7 min ≈ 2.5-3 h on an RTX 3060. Split grid / random / optuna across Kaggle sessions if needed (same config and seed).

## Member 4: Metrics + Benchmarking (`src/evaluation/`)

| # | File / work | Done when |
|---|---|---|
| 1 | **First (within 2 hours):** `colorization_metrics.py` (PSNR, MAE, SSIM via `torchmetrics` or `skimage`, Hasler-Süsstrunk colorfulness) and `caption_metrics.py` (`nltk` corpus BLEU-1..4 with smoothing, `rouge-score` ROUGE-L, distinct-1/2, % unique). Exact signatures in the interfaces section. Tests: perfect prediction → PSNR=inf/BLEU=1, known toy values. **Push and open a PR early.** | merged into `main` |
| 2 | `benchmark_colorization.py`: run the open-source **Zhang et al. ECCV16 + SIGGRAPH17** pretrained colorizers (`github.com/richzhang/colorization`) and the **grayscale-as-output** baseline on our test split (224×224, same 9 exclusions) → `outputs/benchmark/colorization.csv`. Optional `--ours <final_metrics.json>` to add our row. | CSV with ≥ 3 rows |
| 3 | `benchmark_captioning.py`: run **BLIP** zero-shot (`Salesforce/blip-image-captioning-base`, `transformers`) on our test split, scored with `caption_metrics` against our cleaned references → `outputs/benchmark/captioning.csv`. Optional `--ours`. | CSV |
| 4 | `benchmark_classification.py`: one table from our existing `final_metrics.json` files (Scratch V3, ResNet18 variants) plus a list of published CUB-200-2011 results (backbone, resolution, boxes yes/no, accuracy, source) kept in `configs/published_results.yaml` → `outputs/benchmark/classification.csv` + bar chart. Mark that our ensemble uses ground-truth boxes. | CSV + figure |
| 5 | `gradcam_compare.py`: same 8 test images (4 correct, 4 wrong for the final model), Grad-CAM for Scratch V3 and ResNet18 side by side → `outputs/benchmark/gradcam_scratch_vs_resnet.png`. Reuse `src/visualization/gradcam.py`. | figure |
| 6 | Add `torchmetrics`/`scikit-image`, `nltk`, `rouge-score`, `transformers` to `requirements.txt`. | |

## Member 5: Unified CLI (`src/cli.py`)

| # | File / work | Done when |
|---|---|---|
| 1 | `src/cli.py` with `argparse` subcommands `train`, `predict`, `evaluate`, `gradcam`, `tune`, `demo`, and a **task registry**: `TASKS = {"classification": ClassificationTask(), "colorization": ColorizationTask(), "caption": CaptionTask()}`, each with `.train(args)` / `.predict(args)`. | `python -m src.cli --help` lists everything |
| 2 | **Classification** fully working now: `train --task classification --model scratch_v3 --config configs/scratch_v3.yaml [--set k=v]` → `train_scratch_v3.main`; `--model resnet18 --config configs/transfer_strong_regularization.yaml` → `train_resnet18_enhanced`; `predict --task classification --checkpoint ... --image bird.jpg --top-k 5` → species names + probabilities, for **any** image (PIL → RGB → eval transform, scratch or ResNet normalization by architecture); `gradcam --checkpoint ... --image ... --out cam.png`; `evaluate --checkpoint ... --split val|test` → metrics. | each command runs on a real checkpoint |
| 3 | Colorization and caption handlers call `src.colorization.api` / `src.captioning.api` (lazy import). Until those PRs merge, print `"<task> is not available yet"` and exit with code 2. | works before and after 1/2 merge |
| 4 | `tune --strategy grid|random|optuna --config configs/tuning_v3.yaml` → Member 3's `tuning.py` (lazy import, same fallback). | |
| 5 | `demo --image bird.jpg --out outputs/demo/`: classify (+ Grad-CAM) → convert to gray → colorize → caption, and save one figure with the 4 panels + predicted species + caption. | figure saved |
| 6 | `tests/test_cli.py`: argument parsing and dispatch with mocked task functions (no data, no GPU). | tests pass |
| 7 | `requirements.txt`: merge everyone's additions, pin versions, check `pip install -r requirements.txt` in a fresh venv. Put the **exact commands** in the README "Usage" block. | fresh install works |

---

## Schedule

| When | 1 Colorization | 2 Captioning | 3 Tuning | 4 Metrics/Benchmark | 5 CLI |
|---|---|---|---|---|---|
| **Now → tonight** | dataset + U-Net + first training run | features + vocab + LSTM decoder training | `evaluate_test` flag + grid trials running | metrics modules **merged**, start Zhang benchmark | registry + classification train/predict/gradcam |
| **17 Dec morning** | fine-tune + scratch-backbone runs | beam search + Transformer run | random trials | BLIP benchmark | colorization/caption handlers + `tune` |
| **17 Dec afternoon** | test eval + figures + `api.py` | test eval + figures + `api.py` | Optuna trials + comparison | classification benchmark + Grad-CAM compare | `demo` + tests + requirements |
| **17 Dec 22:00** | **Code freeze: every PR open** | | | | |
| **18 Dec morning** | fix review comments, merge to `main`, run every CLI command from a fresh clone | | | | |

**If time runs out, cut in this order:** Scratch V3 variants in Milestone 2 → Transformer decoder → 200-epoch tuned retrain → `demo` figure.
**Never cut:** colorization + captioning trained and evaluated, Grid + Random + Optuna comparison, CLI train + predict for all 3 tasks, benchmarks.
