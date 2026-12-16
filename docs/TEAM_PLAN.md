# Team Plan: Finishing "From Pixels to Language"

Written 16 Dec 2026. **Milestone 2 + final deliverables are due Thu 18 Dec (Week 14); discussions start Fri 19 Dec.**
Every item below comes from the project spec (section numbers refer to the PDF). Tick boxes as you go, in your own PR.

---

## 0. Where we are

| Spec item | Status | Where |
|---|---|---|
| 1.1 EDA, cleaning, preprocessing, augmentation | Done | `docs/eda_findings.md`, `src/data/` |
| Caption splitting/cleaning + vocabulary | Done (built, not yet used by a model) | `src/data/captions.py` |
| 1.2 Scratch CNN (baseline) | Done, V3: **67.98% test** | `docs/scratch_cnn_experiments.md` §10 |
| 1.2 Transfer learning | Done, enhanced ResNet18: **79.62% test** (full image), 82.72% ensemble with GT boxes | `docs/CLASSIFICATION_README.md` |
| 5.6 Grad-CAM | Done for V2/ResNet18 and V3 | `outputs/evaluation/figures/gradcam/`, `outputs/figures/scratch_v3/` |
| 5.7 Experiment tracking (MLflow) | Partly: runs logged, no consolidated view or screenshots | `mlruns/`, `mlflow.db` |
| 5.8 Grid + Random search | Partly: old V2 trials at bs 8, some recovered from logs | `outputs/comparison/` |
| 5.8 **Optuna** + 3-way tuning comparison | **Not started** | |
| 5.10 Metrics, classification | Done | `src/evaluation/metrics.py` |
| 5.10 Metrics, colorization + captioning | **Not started** | |
| 5.11 Benchmarking | Partly: framework only, no external models or published numbers | `src/evaluation/benchmark.py` |
| 2.1 **Colorization** | **Not started** | |
| 2.2 **Captioning** | **Not started** | |
| 5.3 **CLI** (train + predict for every task) | **Not started**: `src/cli.py` is empty | |
| 7 Report (PDF) / README / requirements | **Not started** / partial / partial | |
| 8 Drive with all models, video demo, TeamXX.zip | **Not started** | |

---

## 1. Shared contracts (frozen today, so nobody waits for anybody)

Everyone codes against these interfaces **from the start**. If you need to change one, post in the group first.

### 1.1 Encoders (already exist, both give the same shapes)

| Encoder | Build | Checkpoint (Drive + local path) | Normalization |
|---|---|---|---|
| Scratch V3 | `src.training.train_scratch_v3.load_trained_model(path)` → `model.encoder` | `checkpoints/scratch_cnn_v3/scratch_v3_final/best_model.pt` | `model_type="scratch_cnn"` |
| ResNet18 (enhanced, strong reg.) | see `docs/CLASSIFICATION_README.md` | `checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt` | `model_type="resnet18"` |

Both: `encoder.forward_features(x) -> [B, 512, 7, 7]`, `encoder(x) -> [B, 512]`, input `[B, 3, 224, 224]`.
Scratch V3 also has `encoder.forward_pyramid(x) -> [B,64,56,56], [B,128,28,28], [B,256,14,14], [B,512,7,7]`
(U-Net skips). For ResNet18, take the same four levels from `backbone[4]..backbone[7]` (layer1..layer4).

**Default backbone for Milestone 2: ResNet18 (strong regularization).** Scratch V3 is the comparison
experiment ("does pretraining carry into the next task?"), so run it if time allows.

### 1.2 Task API (what the CLI calls)

Each Milestone 2 task lives in its own package and exposes **exactly** these two functions:

```python
# src/colorization/api.py  and  src/captioning/api.py
def train(config_path: str, overrides: list[str] | None = None) -> dict:
    """Train from a YAML config (overrides: ["train.epochs=5", ...]). Returns final val metrics."""

def predict(checkpoint_path: str, image_path: str, output_path: str | None = None, **kwargs):
    """Colorization: saves and returns the colorized RGB image (PIL).
       Captioning:  returns the caption string (kwargs: beam_size=3)."""
```

Copy the config/override pattern from `src/training/train_scratch_v3.py` (`load_config`, `--set key=value`).

### 1.3 Metric functions (Member D writes them first; until they are merged, use a local copy)

```python
# src/evaluation/colorization_metrics.py   (inputs: float RGB in [0, 1], shape [B, 3, H, W])
def colorization_metrics(pred_rgb, target_rgb) -> dict:   # {"psnr", "mae", "ssim", "colorfulness_pred", "colorfulness_target"}

# src/evaluation/caption_metrics.py
def caption_metrics(hypotheses: list[str], references: list[list[str]]) -> dict:
    # {"bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "meteor" (optional), "distinct_1", "distinct_2", "unique_captions_pct"}
```

### 1.4 Rules for everyone

- **Validation only for decisions.** The test set has already been used for classification. Use test
  only once per final model, for the final table.
- Same split for every task: `create_dataloaders` / `load_partitions` (5,393 / 598 / 5,794).
- **Every training run goes to MLflow.** Experiment names: `cub200-colorization`, `cub200-captioning`,
  `cub200-tuning-v3`. Each run logs its full config, per-epoch metrics and the checkpoint path.
- Outputs: `outputs/<task>/figures`, `outputs/<task>/results`. Checkpoints: `checkpoints/<task>/<run>/` (git-ignored, upload to Drive).
- **Commit from your own account, small commits, every few hours.** Grades are individual and GitHub history is evidence.
- One branch per workstream, PR into `main`, one reviewer. Add your dependencies to `requirements.txt` in your own PR.
- On Windows: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` after the first download, few DataLoader workers
  (each costs ~70 s to start and ~0.5 GB RAM), keep `channels_last` off (6x slower on our RTX 3060).

---

## 2. Workstreams (one per member, independent once the contracts above are fixed)

> Owners: fill in your name. Each workstream also writes its own report sections (§3).

### Member A: Colorization (Task 2.1, 10% of the grade) · Owner: ________ · branch `feature/colorization`

- [ ] `src/colorization/dataset.py`: wraps the CUB partitions and returns `(gray_input [3,224,224], target)`.
  - Work in **Lab** space: input L (repeated to 3 channels, then the encoder's normalization), target **ab**
    scaled to [-1, 1]. Justify the choice in the report: it separates lightness (given) from colour (predicted).
  - **Exclude the 9 truly grayscale photos** (`colorization_exclude` in `configs/data.yaml`).
  - Augmentation: geometric only (flip, RandomResizedCrop with `scale=(0.6, 1)`). **No colour jitter**: it would change the target.
  - Library for RGB↔Lab: `kornia.color` (GPU) or `skimage.color` (CPU). Add it to requirements.
- [ ] `src/colorization/model.py`: **U-Net**. The encoder is a pretrained backbone (pyramid levels 56/28/14/7);
  the decoder uses upsample + conv blocks with skip concatenation, and the output is 2 channels with `tanh`.
  Option `freeze_encoder: true|false`.
- [ ] `src/colorization/train.py` + `configs/colorization.yaml`: AdamW, cosine schedule, AMP, MLflow, best checkpoint on val PSNR.
- [ ] Experiments (each one a run in MLflow, ~15-25 epochs each):
  1. ResNet18 backbone, frozen encoder, L1 loss: **baseline**
  2. ResNet18 backbone, fine-tuned encoder (10x lower lr on the encoder)
  3. Scratch V3 backbone (same settings as the better of 1/2)
  4. Stretch: a loss that fights grey/sepia outputs (perceptual VGG loss, or class-rebalanced ab bins as in Zhang et al. 2016)
- [ ] Evaluate the final model on test with D's `colorization_metrics` (fall back to a local copy until it is merged).
  Also report the **"grayscale output" trivial baseline** (PSNR of the gray image vs the colour target). Every model must beat it.
- [ ] Figures: grayscale | prediction | ground truth grid (best, median and worst PSNR), training curves,
  experiment comparison bar chart.
- [ ] `src/colorization/api.py` (`train`, `predict`) as in §1.2.
- [ ] Report: Models and Experiments sections for colorization, the final colorization choice, its failures.

### Member B: Captioning (Task 2.2, 10%) · Owner: ________ · branch `feature/captioning`

- [ ] `src/captioning/features.py`: the encoder is **frozen** (spec), so **precompute features once**:
  `[N, 49, 512]` fp16 per split (no augmentation) → `outputs/captioning/features_<encoder>_<split>.pt`.
  This makes decoder training minutes instead of hours.
- [ ] `src/captioning/dataset.py`: captions from `clean_captions`, vocabulary from **train only** with
  `build_vocabulary` (`MIN_FREQ=5`, `MAX_LEN=26`). Each epoch samples 1 of the 7-10 captions per image.
  Save the vocabulary (JSON) next to the checkpoint.
- [ ] `src/captioning/models.py`: two decoders over the 49 region features:
  1. **LSTM with soft attention** (Show, Attend and Tell, Xu et al. 2015): **baseline**
  2. **Transformer decoder** (2-3 layers, d=512, 8 heads, cross-attention to the 49 regions)
- [ ] `src/captioning/train.py` + `configs/captioning.yaml`: teacher forcing, cross-entropy (ignore `<pad>`),
  label smoothing 0.1, dropout, AdamW, early stopping on **val BLEU-4**, MLflow.
- [ ] `src/captioning/decode.py`: **autoregressive** greedy and **beam search** (k=3/5), stop at `<end>` or `MAX_LEN`.
- [ ] Experiments: LSTM vs Transformer; greedy vs beam; ResNet18 vs Scratch V3 features (cheap: decoder only).
- [ ] Evaluate on test with D's `caption_metrics`, **all cleaned captions of an image as references**.
- [ ] Figures: image + generated caption + 2-3 reference captions (good and bad cases); LSTM attention maps
  over the image for each word; training curves. The EDA warns about **template captions**, so report
  `distinct-n` / % unique generated captions and show that the decoder does not output one caption for every bird.
- [ ] `src/captioning/api.py` (`train`, `predict`) as in §1.2.
- [ ] Report: Models and Experiments sections for captioning, the final choice, failures.

### Member C: Hyperparameter tuning, Grid vs Random vs **Optuna** (Task 1, spec 5.8) + tracking (5.7) · Owner: ________ · branch `feature/optuna-tuning`

The existing grid and random results are on the old V2 (bs 4/8), with some trials recovered from logs,
and `docs/CLASSIFICATION_README.md` lists "systematic Grid Search and Random Search" as outstanding.
Redo all three methods **on the same model, the same search space and the same budget**, so the comparison is fair.

- [ ] Model: **Scratch V3** (`configs/scratch_v3.yaml`) on a **25-epoch proxy schedule** (about 5-7 min per trial
  on an RTX 3060, more on a Kaggle T4). Tuning matters most for a model trained from scratch, and it gives the
  report its "baseline vs tuned" comparison.
- [ ] Search space (3 hyperparameters):
  `optimizer.lr` ∈ [0.02, 0.12] (log), `optimizer.weight_decay` ∈ [1e-4, 1e-3] (log), `regularization.mix_prob` ∈ [0.2, 0.8].
  Grid = 2×2×2 corners {0.03, 0.08} × {2e-4, 6e-4} × {0.3, 0.7} = **8 trials**; Random = **8 trials**; Optuna = **8 trials**.
- [ ] Add a `train.evaluate_test: false` option to `train_scratch_v3.main()` so tuning never touches the test set,
  and read each trial's best val macro-F1 from its return value / `history.csv`.
- [ ] `src/training/optuna_search.py`: `optuna.create_study(direction="maximize", sampler=TPESampler(seed=42),
  pruner=MedianPruner(n_warmup_steps=8))`. Report val macro-F1 every epoch via `trial.report`, and
  `trial.should_prune()` → `raise optuna.TrialPruned()`. Store the study in `sqlite:///optuna.db`. Add `optuna` to requirements.
- [ ] Add `"optuna"` as a third strategy next to grid/random in `src/training/tuning.py` and extend `configs/tuning.yaml`.
- [ ] Comparison table + figures: best val macro-F1, trials run, trials pruned, wall-clock time, best config,
  best-so-far vs trial curve for the 3 methods, and Optuna's `plot_param_importances` and `plot_optimization_history`.
- [ ] Stretch: retrain the best config for the full 200 epochs → "Scratch V3 tuned" row, evaluated once on test.
- [ ] Tracking: run `mlflow ui --backend-store-uri sqlite:///mlflow.db`, take **screenshots** (runs table, run comparison,
  metric curves) for every task once A and B log their runs. Export a CSV of all runs → `outputs/tracking/`.
- [ ] Report: §5 Hyperparameter tuning (search spaces, methods, comparison) and §6 Experiment tracking (screenshots).

### Member D: Metrics + Benchmarking (5.10, 5.11, 5% + part of every task) + Grad-CAM wrap-up · Owner: ________ · branch `feature/benchmarking`

- [ ] **Today, first:** `src/evaluation/colorization_metrics.py` and `src/evaluation/caption_metrics.py` with the
  signatures in §1.3, plus unit tests. Libraries: `torchmetrics` or `skimage.metrics` (PSNR/SSIM), `nltk`
  (corpus BLEU with smoothing), `rouge-score` (ROUGE-L). Pin them in requirements. Merge early, since A and B use them.
- [ ] Write the "what it is / what it measures / what our score means" paragraph for every metric (spec 5.10).
- [ ] **Classification benchmark:** a table of published CUB-200-2011 results on the official split, with each
  paper's backbone, resolution and whether it used boxes. Next to it: our Scratch V3, ResNet18 and ensemble.
  Explain the differences (backbone size, resolution, pretraining data, part annotations).
  **Flag that our 82.72% ensemble uses ground-truth test boxes**, so it is only comparable with methods that also do.
- [ ] **Colorization benchmark:** run the open-source pretrained models of Zhang et al. (ECCV 2016 and SIGGRAPH 2017,
  `github.com/richzhang/colorization`) on **our test split at 224×224**, scored with our metrics. Also score the
  grayscale trivial baseline.
- [ ] **Captioning benchmark:** run an open-source captioner zero-shot, e.g. BLIP (`Salesforce/blip-image-captioning-base`,
  `transformers`), on our test split with our caption metrics. Add published CUB captioning numbers if you find
  them on the same split. Explain the domain mismatch (BLIP writes generic captions, not CUB's attribute style).
- [ ] Put the benchmark scripts in `src/evaluation/benchmark_<task>.py` and the results in `outputs/benchmark/`. At the end, fill in
  A's and B's final test numbers from their `final_metrics.json`. That is the only point where D waits for anyone.
- [ ] Grad-CAM: one figure for the **final** classification model (correct and wrong, like `outputs/figures/scratch_v3/`)
  plus scratch vs ResNet side by side on the same images. Write the analysis paragraph.
- [ ] Report: §7 Evaluation (metric definitions), §8 Explainability, §9 Benchmarking.

### Member E: CLI, reproducibility, report assembly, video, submission (5.3, 9.4, 9.5, 7, 8: 5% + 5% + report 10%) · Owner: ________ · branch `feature/cli`

- [ ] `src/cli.py`, a **task registry** (one handler class per task, registered in a dict: open/closed principle):
  ```
  python -m src.cli train    --task classification --model scratch_v3 --config configs/scratch_v3.yaml [--set k=v ...]
  python -m src.cli train    --task classification --model resnet18   --config configs/transfer_strong_regularization.yaml
  python -m src.cli predict  --task classification --checkpoint ... --image bird.jpg [--top-k 5]
  python -m src.cli gradcam  --task classification --checkpoint ... --image bird.jpg --out cam.png
  python -m src.cli tune     --strategy grid|random|optuna --config configs/tuning.yaml
  python -m src.cli train    --task colorization --config configs/colorization.yaml
  python -m src.cli predict  --task colorization --checkpoint ... --image bird.jpg --out colored.png
  python -m src.cli train    --task caption --config configs/captioning.yaml
  python -m src.cli predict  --task caption --checkpoint ... --image bird.jpg [--beam-size 3]
  python -m src.cli demo     --image bird.jpg          # all three tasks on one image (for the video)
  ```
  Build classification fully now. Colorization and caption call `src.<task>.api.train/predict` (§1.2), so the CLI
  works the moment A's and B's PRs land. Until then they print a clear "not available yet". Add tests for
  argument parsing and dispatch (with mocked task functions).
- [ ] `predict` must work on **any** image, not only CUB images: load with PIL, convert to RGB, apply the eval transform.
- [ ] **Drive:** one folder with every checkpoint in the same paths as in the repo, plus vocab/config files.
  Link in README. Ask each owner for their files.
- [ ] **README.md** rewrite: environment setup (Python version, CUDA/CPU torch install, `pip install -r requirements.txt`),
  dataset download, where to put the Drive checkpoints, exact train/predict commands for every task, how to run the tests.
- [ ] **Reproducibility check on 18 Dec morning:** fresh clone → fresh venv → follow README → every `predict` command works.
- [ ] **Report** (LaTeX recommended): create the skeleton today with the 13 sections of spec §7 and `refs.bib`,
  in `report/`. Write §1 Introduction, §2 Data (from `docs/eda_findings.md`), §12 Team contributions
  (from `git shortlog -sn` and the PRs). Assemble everyone's sections and compile the PDF.
- [ ] **Video demo** (3-5 min): CLI on 2-3 bird images: classify + Grad-CAM → colorize the grayscale version → caption.
- [ ] **TeamXX.zip**: Drive link, GitHub link, README.md, requirements.txt, report PDF, video (or a link). Upload to the LMS.

---

## 3. Report section owners (spec §7)

| # | Section | Owner |
|---|---|---|
| 1 | Introduction | E |
| 2 | Data: EDA, cleaning, preprocessing, augmentation | E (from `docs/eda_findings.md`; the EDA author reviews) |
| 3 | Models (every architecture, with diagrams) | Classification: from `docs/scratch_cnn_experiments.md` + `docs/CLASSIFICATION_README.md`; A colorization; B captioning |
| 4 | Experiments (baseline vs tuned, scratch vs transfer) | A, B, C, + existing classification docs |
| 5 | Hyperparameter tuning | C |
| 6 | Experiment tracking (screenshots) | C |
| 7 | Evaluation (metrics explained + interpretation) | D (definitions); A, B (interpretation of their scores) |
| 8 | Explainability (Grad-CAM) | D |
| 9 | Benchmarking | D |
| 10 | Final selection per task | Classification: whole team decides; A; B |
| 11 | Failures and limitations | Everyone, for their own part |
| 12 | Team contributions | E |
| 13 | References | Everyone adds to `refs.bib` |

Every section: what we did, **why** (justification), what did not work. Honesty is graded (spec 9.2).

---

## 4. Timeline

| When | A Colorization | B Captioning | C Tuning | D Benchmark | E CLI / report |
|---|---|---|---|---|---|
| **16 Dec evening** | dataset + Lab pairs + U-Net shapes | feature extraction (both encoders) + vocab | `evaluate_test` flag + grid runs start | **metrics modules merged** | CLI skeleton + classification predict; report skeleton |
| **17 Dec morning** | baseline run + fine-tune run | LSTM-attention training + beam search | random search | Zhang colorizers + BLIP on test | README, Drive folder |
| **17 Dec afternoon** | scratch-backbone run, figures | Transformer run, figures, attention maps | Optuna + comparison figures | classification benchmark table, Grad-CAM | `demo` command, CLI tests |
| **17 Dec 22:00** | **Feature freeze: all PRs open** | | | | |
| **18 Dec morning** | final test metrics + report sections | final test metrics + report sections | MLflow screenshots + sections | fill final benchmark tables | fresh-clone check, assemble report |
| **18 Dec afternoon** | review the report together, record the video, **zip + upload** | | | | |
| **18 Dec evening** | **Discussion prep** (see §6) | | | | |

Compute: share GPUs. Kaggle gives 2×T4 (30 h/week per account), Colab a T4, and one member has a local RTX 3060.
B's decoder training on precomputed features is light. A and C are the GPU-heavy workstreams, so give them priority.

---

## 5. Minimum vs stretch (if time runs out, cut from the bottom)

Required by the spec, do not cut:
colorization model + PSNR/MAE + visuals · captioning with an autoregressive decoder on a frozen encoder + BLEU/ROUGE-L + visuals ·
Grid + Random + Optuna comparison · CLI train + predict for all 3 tasks · benchmarking for every task ·
MLflow for every task · report with all 13 sections · README · Drive · video · zip.

Stretch, cut first: scratch-backbone variants in Milestone 2 · perceptual/rebalanced colorization loss ·
second captioning decoder · full 200-epoch retrain of the tuned V3 · METEOR/CIDEr · attention-map figures.

---

## 6. Discussion preparation (35% of the grade, individual)

Each member is examined on **the whole project**, not only their part (spec 9.1).
On 18 Dec evening each owner gives a 10-minute walkthrough of their workstream to the others. Everyone must be able to answer:

- Why the EDA led to our preprocessing: grayscale exclusions, leakage removal, crop scale 0.6/0.4, no hue jitter, caption cleaning, `MAX_LEN=26`.
- Why V1/V2 failed (batch size 4 breaks BatchNorm, 20 epochs) and what fixed V3. Scratch vs transfer: why pretraining wins with ~27 images per class.
- Grid vs Random vs Optuna (TPE + pruning): how each one works and what our comparison showed.
- How Grad-CAM is computed (gradients of the class score, global-averaged into channel weights, ReLU of the weighted activations).
- Why colorization works in Lab space, what the U-Net skips do, and why L1 gives desaturated colours. What PSNR/MAE/SSIM measure.
- Teacher forcing vs autoregressive inference, greedy vs beam search, attention. What BLEU-4 and ROUGE-L measure and why they reward templates.
- Why each benchmark is fair or unfair (same split, same metrics, boxes, pretraining data).
- Your own commits: be ready to open any file you wrote and explain it line by line.
