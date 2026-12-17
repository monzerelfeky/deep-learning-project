# Scratch CNN — Architecture and Experimental Results

**Project:** From Pixels to Language
**Dataset:** CUB-200-2011
**Task:** Fine-grained bird species classification (200 classes)
**Contribution:** Member 3 — CNN From Scratch

## 1. Objective

The objective was to design, implement, and train a convolutional neural network from scratch, without using pretrained weights, to classify bird images into 200 species.

Two custom architectures were implemented and evaluated to establish a baseline and investigate whether a deeper residual architecture could improve classification performance.

## 2. CNN V1 — Baseline Architecture

The first architecture consists of four convolutional blocks, with channel dimensions of 32, 64, 128, and 256.

Each block contains:
- A 3×3 convolution
- Batch normalization
- ReLU activation
- 2×2 max pooling

Global average pooling converts the final spatial feature maps into a 256-dimensional feature vector, followed by a linear classifier producing 200 logits.

**Parameters:** 440,776
**Optimizer:** Adam
**Learning rate:** 0.001
**Batch size:** 4
**Training epochs:** 20

## 3. CNN V2 — Residual Architecture

The second architecture introduces residual connections to improve feature propagation through the network.

It contains an initial convolutional stem followed by four residual stages with channel dimensions of 32, 64, 128, and 256.

Residual blocks contain two 3×3 convolutions, batch normalization, ReLU activations, and shortcut connections. Projection shortcuts are used where channel dimensions or spatial resolution change.

**Parameters:** 1,278,888
**Optimizer:** AdamW
**Initial learning rate:** 0.001
**Weight decay:** 0.0001
**Scheduler:** ReduceLROnPlateau
**Batch size:** 4
**Training epochs:** 20

## 4. Experimental Results

| Metric | CNN V1 | CNN V2 |
|---|---:|---:|
| Parameters | 440,776 | 1,278,888 |
| Best validation accuracy | 10.87% | 16.05% |
| Best validation macro-F1 | 0.0752 | 0.1350 |
| Best epoch | 20 | 19 |

CNN V2 achieved a 5.18 percentage-point improvement in validation accuracy and a higher macro-F1 score compared with CNN V1.

The improvement cannot be attributed exclusively to residual connections because the optimizer and learning-rate scheduling also changed.

## 5. Training Analysis

Both models improved over the training period, demonstrating that the implementations learned useful classification features.

CNN V2 achieved better classification performance, although validation loss was unstable and some incorrect predictions were highly confident.

The dataset presents a challenging fine-grained classification problem because many bird species share similar visual characteristics.

The results are therefore reported as experimental baselines rather than as an optimized final classification system.

## 6. Encoder Reusability

Both architectures implement the shared BaseEncoder interface.

CNN V2 provides:
- Spatial feature maps: `[B, 256, 14, 14]`
- Pooled feature vectors: `[B, 256]`
- Classifier logits: `[B, 200]`
- Grad-CAM target layer: `stage4.conv2`

The best CNN V2 checkpoint was successfully loaded and tested for output compatibility.

## 7. Selected Scratch Model

CNN V2 was selected as the stronger scratch CNN baseline because it achieved higher validation accuracy and macro-F1.

The CNN V1 implementation and experiment results are retained for comparison.

## 8. Experiment Artifacts

**Models**
- `src/models/scratch_cnn.py`
- `src/models/scratch_cnn_v2.py`

**Training**
- `src/training/train_scratch.py`
- `src/training/train_scratch_v2.py`

**Configuration**
- `configs/scratch.yaml`

**Best checkpoints**
- `checkpoints/scratch_cnn/experiment_01/best_model.pt`
- `checkpoints/scratch_cnn/experiment_02/best_model.pt`

**Training histories**
- `outputs/training/scratch_cnn_experiment_01.csv`
- `outputs/training/scratch_cnn_experiment_02.csv`

**Visualizations**
- `outputs/figures/scratch_train_accuracy.png`
- `outputs/figures/scratch_val_accuracy.png`
- `outputs/figures/scratch_train_loss.png`
- `outputs/figures/scratch_val_loss.png`
- `outputs/figures/scratch_val_f1.png`

## 9. Conclusion

The contribution successfully implements and evaluates two custom CNN architectures trained entirely from scratch.

CNN V2 provides the stronger baseline and a reusable visual encoder for subsequent project components.

Further hyperparameter optimization, transfer learning, Grad-CAM evaluation, and external benchmarking are handled by the respective team members.
---

## 10. CNN V3: Optimised From-Scratch Encoder (final scratch model)

**Result: 67.98% test accuracy (68.62% with flip-TTA), macro-F1 0.678, top-5 87.8%,
trained entirely from scratch.** V2 reached 16.05% validation accuracy. V3 also beats the
frozen ImageNet ResNet18 (60.9% val), is 5.7 points below the 20-epoch fine-tuned one (71.4% val)
and 11.6 points below the enhanced full-image ResNet18 (79.62% test, docs/CLASSIFICATION_README.md).
That gap is the value of ImageNet pretraining on a dataset with about 27 images per class.

### 10.1 Diagnosis of V1/V2

| Symptom in V1/V2 | Cause | Fix in V3 |
|---|---|---|
| Validation loss jumps between 6 and 9.8 while training loss falls smoothly | **Batch size 4**: BatchNorm running statistics estimated from 4 images are noise, so eval-mode BN does not match train-mode BN | Batch size **64**, `drop_last` on train |
| Still improving at epoch 20 | Schedule far too short for a network without pretrained weights | **200 epochs**, 5-epoch linear warmup + cosine decay (per step) |
| 1.3M parameters, one block per stage, 32 channels at full 224x224 resolution | Low capacity and spending compute at the wrong resolution | ResNet-18-sized encoder (11.4M) with a stride-2 stem |
| Over-confident wrong predictions | No label regularisation | Label smoothing 0.1 + Mixup/CutMix |
| ~27 images per class | Overfitting risk grows with capacity | Strong augmentation, stochastic depth, dropout, weight EMA |

### 10.2 Architecture: `ScratchCNNEncoderV3` (SE-ResNet-18-D)

- **ResNet-C stem**: three 3x3 convs (32-32-64), first with stride 2, then 3x3 max-pool → 56x56.
- **4 stages x 2 BasicBlocks**, widths 64-128-256-512. Each block: conv-BN-ReLU-conv-BN, then
  **Squeeze-and-Excitation**, then **stochastic depth** (rate rises linearly from 0 to 0.05).
- **ResNet-D shortcut**: average-pool, then 1x1 conv when downsampling, so the shortcut no
  longer drops 3/4 of the activations as a strided 1x1 conv does.
- **Zero-initialised last BN** in every residual branch: each block starts as an identity.
- Head (in `BirdClassifier`): global average pool → dropout 0.2 → linear 512→200.
- Output `[B, 512, 7, 7]`, **the same shape as `ResNet18Encoder`**, so Phase 2 decoders can
  swap the scratch and pretrained encoders without code changes. `forward_pyramid()` also returns
  the 4 stage outputs (56², 28², 14², 7²) for U-Net skip connections in colorization.
- Activation is configurable (`model.activation`: relu / silu / gelu / ...). ReLU was kept: on
  CIFAR-10 the differences between modern activations are about 1-2% (course Tutorial 06), far
  smaller than the effects fixed above.

### 10.3 Training recipe (`configs/scratch_v3.yaml`)

| Setting | Value | Why |
|---|---|---|
| Optimiser | SGD, Nesterov momentum 0.9, lr 0.05 | Standard and well-tested for ResNets trained from scratch |
| Weight decay | 5e-4, **not** on BN weights or biases | Decaying BN scales and biases only hurts (Bag of Tricks) |
| Schedule | 5 warmup epochs + cosine to 1e-5, 200 epochs | Warmup avoids early divergence with a large lr and zero-init BN |
| Loss | Cross-entropy, label smoothing 0.1 | Calibration; V2 was over-confident |
| Mixup / CutMix | α=0.2 / α=1.0, on 60% of batches, off for the last 10 epochs | Strongest regulariser for small data; final clean epochs re-align with test images |
| Augmentation (`strong`) | RandomResizedCrop(scale 0.4-1), h-flip, TrivialAugmentWide, RandomErasing(p=0.25) | 0.4 keeps 84% of the bird on average (EDA §6); TrivialAugment has no hue op, but its color ops, mostly Equalize and Solarize, still clearly shift the colors of about 8% of images (EDA §10) |
| EMA of weights | decay 0.999 | Smooths SGD noise; the EMA weights were best for most of training |
| Selection | best validation macro-F1 over raw and EMA weights | Team-wide selection metric |
| Precision | AMP fp16 | About 2x faster on an RTX 3060 |

### 10.4 Results (same split as every Phase 1 model: 5,393 train / 598 val / 5,794 test)

| Model | Params | Best val acc | Val macro-F1 | Test acc | Test macro-F1 |
|---|---:|---:|---:|---:|---:|
| Scratch V1 (bs 4, 20 ep) | 0.44M | 10.87% | 0.075 | - | - |
| Scratch V2 (bs 4, 20 ep) | 1.28M | 16.05% | 0.135 | - | - |
| Scratch V2, grid-search best (bs 8, 20 ep) | 1.28M | 20.90% | 0.188 | - | - |
| **Scratch V3 (this section)** | **11.39M** | **65.72%** | **0.650** | **67.98%** | **0.678** |
| Scratch V3 + horizontal-flip TTA | 11.39M | 65.38% | 0.647 | **68.62%** | **0.685** |
| ResNet18 frozen (ImageNet) | 11.2M | 60.87% | 0.599 | see evaluation | |
| ResNet18 fine-tuned (ImageNet) | 11.2M | 71.40% | 0.704 | see evaluation | |
| Enhanced ResNet18, full image (ImageNet) | 11.2M | - | - | 79.62% | - |
| Enhanced ResNet18 ensemble (uses ground-truth boxes) | 2 x 11.2M | - | - | 82.72% | 0.826 |

Test top-5 accuracy: 87.76% (88.02% with TTA). Test macro-precision 0.686, macro-recall 0.681.
Best checkpoint: epoch 177, EMA weights. Total training time: 58 minutes on an RTX 3060 Laptop GPU.

Progress during training (validation accuracy, raw / EMA weights, train accuracy):

| Epoch | 20 | 50 | 75 | 100 | 150 | 177 (best) | 200 |
|---|---|---|---|---|---|---|---|
| Raw | 5.5% | 25.9% | 48.3% | 53.2% | 59.0% | 64.4% | 65.2% |
| EMA | 10.2% | 39.3% | 55.4% | 61.7% | 64.5% | **65.7%** | 65.1% |
| Train (augmented) | 8.1% | 32.8% | 44.9% | 58.8% | 72.4% | 76.9% | 91.9% |

![V3 training curves](../outputs/figures/scratch_v3/training_curves.png)
![Model comparison](../outputs/figures/scratch_v3/model_comparison.png)

### 10.5 Interpretation

- **Test (68.0%) is above validation (65.7%).** That is within the noise of a 598-image
  validation set: the standard error of an accuracy near 66% over 598 images is about 1.9 points.
- **EMA weights lead the raw weights by up to 13 points mid-training**, while the lr is high.
  The gap closes as the cosine schedule brings the lr toward zero.
- **Validation plateaus at about 65% from epoch 170.** The last 10 clean epochs (no Mixup/CutMix)
  raise training accuracy from 81% to 92% and lower validation loss (1.69 → 1.58), so predictions
  are better calibrated, but validation accuracy stays flat. The 92% vs 65% gap is the data
  ceiling of about 27 images per class without pretraining.
- **Macro-F1 ≈ accuracy** (0.678 vs 0.680): performance is spread evenly over the 200 classes
  rather than carried by a few easy ones. The dataset is almost balanced (EDA §2).
- **Top-5 is 87.8%**: when the model is wrong, the true species is usually among its top
  guesses. Most errors are between sibling species.

### 10.6 Error analysis and Grad-CAM

The most frequent test confusions (`outputs/figures/scratch_v3/confused_pairs.csv`) are all
genuinely hard pairs: Great Grey vs Loggerhead Shrike (11), American Crow vs Fish Crow (9),
Acadian vs Yellow-bellied Flycatcher (9), Caspian vs Elegant Tern (9 + 8), California vs Western
Gull (8), Common vs Arctic Tern (8 + 7), and Chuck-will's-widow vs Whip-poor-will (7 + 7). The
last pair contains the duplicated photo with conflicting labels documented in `configs/data.yaml`.

![Grad-CAM correct](../outputs/figures/scratch_v3/gradcam_correct.png)
![Grad-CAM wrong](../outputs/figures/scratch_v3/gradcam_wrong.png)

Grad-CAM (`stages[-1][-1].conv2`) puts the attention on the bird's body in both correct and wrong
predictions, not on background, feeders or branches. Among the six most confident "wrong"
predictions, at least two look like **label noise with the model correct**:
- the test image labelled *Red-headed Woodpecker* shows a Red-bellied Woodpecker (barred back,
  red nape only), and the model predicts Red-bellied Woodpecker;
- the image labelled *Chipping Sparrow* shows a blue-headed, orange-breasted bunting, and the
  model predicts Lazuli Bunting.

The other errors are between near-identical species (Elegant vs Caspian Tern, Louisiana vs
Northern Waterthrush, Forster's vs Least Tern).

### 10.7 Limitations and what was not done

- **No per-component ablation.** V3 changes the batch size, schedule, architecture and
  regularisation at once, so the gain cannot be split between them. The recipe was chosen from
  established practice for small-data training from scratch, and every switch is configurable
  for ablations, e.g. `--set model.use_se=false`, `--set regularization.mix_prob=0`,
  `--set data.augmentation=basic`, `--set model.activation=silu`.
- **Single seed.** Results from one run (seed 42); expect about ±1 point between seeds.
- **Engineering notes.** On this machine (Windows, RTX 3060 Laptop, torch 2.5), `channels_last`
  made training **6x slower** (147 vs 866 img/s for a plain ResNet18), so it is off. Each Windows
  DataLoader worker takes about 70 s to start and about 0.5 GB of RAM, so only the train loader
  uses (persistent) workers and the 598 validation images are cached on the GPU once.
- **Tuning (added for Milestone 2).** Grid Search, Random Search and Optuna found settings that learn faster but end at the
  same validation accuracy (65.9% against 65.7%), so the recipe above is unchanged. See `docs/tuning.md`.
- **Next steps:** longer schedule (300 epochs), higher resolution (fine-grained cues are small),
  SiLU activation, and a seed sweep.

### 10.8 Reproduce

```bash
python -m src.training.train_scratch_v3 --config configs/scratch_v3.yaml           # ~1 h on an RTX 3060
python -m src.visualization.scratch_v3_report --run-dir checkpoints/scratch_cnn_v3/scratch_v3_final
python -m src.evaluation.run_evaluation --split test   # includes scratch_cnn_v3 when its checkpoint exists
python -m pytest tests/test_scratch_cnn_v3.py -v
```

Artifacts: `outputs/training/scratch_v3/` (history.csv, final_metrics.json, config.yaml, train.log),
`outputs/figures/scratch_v3/`, MLflow experiment `cub200-scratch-cnn-v3` (`sqlite:///mlflow.db`).
Checkpoint (45 MB, not in git): `checkpoints/scratch_cnn_v3/scratch_v3_final/best_model.pt`.
Load it with `src.training.train_scratch_v3.load_trained_model(path)`.
