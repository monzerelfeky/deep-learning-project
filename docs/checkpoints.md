# Trained model checkpoints

Every checkpoint the project produced: what it is, how it was trained, what it scores,
what is stored inside it, and which command uses it. Checkpoint files are not committed
to Git because of their size. They live under `checkpoints/` (and `outputs/` for the
tuning trials), at the paths below, which are the defaults the code expects.

**Download:** all trained models are in the team's [Google Drive folder](https://drive.google.com/drive/folders/1w8UM3lrmZ6xB8jeUgBMRq7DdOHkYRWJ8).
Extract each archive and place the files at the paths below, under `checkpoints/` in the
repository root; the code then finds them without extra options.

All scores are on the fixed split used throughout the project: 5,393 training, 598
validation and the 5,794 official CUB test images. "Val" means the validation split,
which was used for every selection decision. "Test" means the official test split,
which was scored once per final model.

## Final models (used by the CLI)

These six files are the complete deployed system. `python -m src.cli predict` loads
the first, fifth and sixth by default.

| # | Task | Path | Size |
|---|---|---|---:|
| 1 | Classification + shared encoder | `checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt` | 124 MB |
| 2 | Classification (box crop, ensemble member) | `checkpoints/resnet18/resnet18_enhanced_bbox/best_model.pt` | 124 MB |
| 3 | Classification (from scratch) | `checkpoints/scratch_cnn_v3/scratch_v3_final/best_model.pt` | 44 MB |
| 4 | Colorization (regression U-Net) | `checkpoints/colorization/COL_EXP_04_frozen_combined_full_recovery/best_model.pt` | - |
| 5 | Colorization (colour-bin U-Net) | `checkpoints/colorization_bins/COL_EXP_07A_bins_unweighted/best_delta_e.pt` | - |
| 6 | Captioning (Transformer on ResNet18) | `checkpoints/captioning/transformer_resnet18/best_model.pt` | 95 MB |

### 1. ResNet18, strong regularisation: the final classifier and the shared encoder

| | |
|---|---|
| What it is | ImageNet-pretrained ResNet18 fine-tuned on CUB, with a dropout + linear 512→200 head. Its backbone is the visual encoder that colorization and captioning reuse. |
| Trained with | `python -m src.cli train --task classification --model resnet18` (config `configs/transfer_strong_regularization.yaml`, `--mode finetune`) |
| Recipe | 384 × 384 input, AdamW, layer-wise learning rates (stem 5e-6 → layer4 1e-4, head 5e-4), progressive unfreezing with a cosine schedule per stage, weight decay 1e-3, dropout 0.4, label smoothing 0.1, MixUp α = 0.2, random erasing p = 0.2, frozen BatchNorm statistics, batch 32, up to 50 epochs, early stopping patience 10, seed 42, mixed precision |
| Selected | Epoch 19 of 30 run, by best val macro-F1 |
| Val | 78.43 % accuracy, macro-F1 0.778 |
| Test | **79.62 % top-1**, 95.37 % top-5, macro-F1 0.796. With the automatic crop (`--auto-crop`): 80.93 % |
| Stored keys | `model_state_dict`, `config` (full recipe), `epoch`, `best_val_macro_f1`, `val_accuracy`, `optimizer_state_dict`, `scaler_state_dict` |
| Used by | `predict/evaluate --task classification` (default), `gradcam` (default), colorization (encoder of both U-Nets), captioning (frozen encoder, copied into checkpoint 6) |

`last_model.pt` in the same folder is the final epoch, kept to resume training. It is not used for inference.

### 2. ResNet18 on the bird box: ensemble member

| | |
|---|---|
| What it is | The same architecture trained on crops around the ground-truth bird box (15 % margin). |
| Trained with | `python -m src.cli train --task classification --model resnet18 --config configs/transfer_bbox.yaml` |
| Recipe | As checkpoint 1, but dropout 0.3, weight decay 5e-4, MixUp α = 0.2 on box crops |
| Selected | Epoch 20, by best val macro-F1 |
| Val | 77.09 % accuracy (78.76 % with multi-crop TTA), macro-F1 0.768 |
| Test | 81.76 % alone with multi-crop TTA; **82.72 %** as the 70 % member of the 30/70 ensemble with checkpoint 1 |
| Used by | `python -m src.inference.ensemble --image bird.jpg --bbox x y w h`. It needs a bird box at inference, so it is not the default model. |

### 3. Scratch CNN V3: the from-scratch baseline encoder

| | |
|---|---|
| What it is | SE-ResNet-18-D trained from random initialisation (11.4 M parameters), same output shape as the ResNet18 encoder (512 × 7 × 7). |
| Trained with | `python -m src.cli train --task classification --model scratch` (config `configs/scratch_v3.yaml`) |
| Recipe | 224 × 224, SGD Nesterov lr 0.05, 5 warm-up epochs + cosine over 200 epochs, weight decay 5e-4 (not on BN/bias), label smoothing 0.1, Mixup/CutMix on 60 % of batches, `strong` augmentation, stochastic depth 0.05, dropout 0.2, weight EMA 0.999, batch 64, mixed precision. 58 min on an RTX 3060 Laptop. |
| Selected | Epoch 177, EMA weights, by best val macro-F1 |
| Val | 65.72 % accuracy, macro-F1 0.650, top-5 86.8 % |
| Test | **67.98 %** top-1 (68.62 % with flip TTA), top-5 87.76 %, macro-F1 0.678 |
| Stored keys | `architecture`, `model_state_dict`, `config`, `epoch`, `weights_source` (raw or EMA), `val_metrics` |
| Used by | `evaluate --task classification --model all`, `gradcam --checkpoint ...`, captioning experiments with the scratch encoder |

`test_predictions.pt` and `val_predictions.pt` in the same folder hold the saved logits used for the error analysis.

### 4. Colorization, regression U-Net (COL_EXP_04)

| | |
|---|---|
| What it is | U-Net decoder over the frozen ResNet18 encoder of checkpoint 1 (skip connections from four stages). Predicts the two Lab chroma channels (ab) from the lightness channel. |
| Trained with | `python -m src.cli train --task colorization --model regression` with `--mode frozen --init-checkpoint <frozen L1 run> --perceptual-weight 0.1 --ssim-weight 0.1 --decoder-lr 0.0001 --epochs 50 --image-size 256 --batch-size 16` |
| Recipe | Initialised from the frozen-encoder L1 baseline, then trained on L1 + 0.1 × perceptual + 0.1 × SSIM loss |
| Selected | Epoch 1 of the recovery run, by val ΔE |
| Val | 24.54 dB PSNR, MAE 0.0447, SSIM 0.939, ΔE 13.38 (with flip averaging: ΔE 13.25) |
| Used by | `predict/evaluate --task colorization`, as the 60 % member of the final blend, with flip averaging |

### 5. Colorization, colour-bin U-Net (COL_EXP_07A)

| | |
|---|---|
| What it is | Same encoder and U-Net, but the head predicts a probability over 313 quantised Lab ab bins. The colour is the temperature-scaled mean of the distribution. |
| Trained with | `python -m src.cli train --task colorization --model bins` with `--mode frozen --epochs 30 --image-size 256 --batch-size 16 --rebalancing off --temperature 0.38 --decoder-lr 0.0003` |
| Recipe | Soft-target cross-entropy over the 313 bins, no rare-colour rebalancing |
| Selected | Epoch 18, by val ΔE (file `best_delta_e.pt`) |
| Val | 24.51 dB, ΔE 13.45 at T = 0.38; ΔE 13.37 at the chosen T = 0.75 |
| Used by | `predict/evaluate --task colorization`, as the 40 % member of the final blend |

**Final colorization system (checkpoints 4 + 5):** 0.6 × regression (flip-averaged) + 0.4 × colour bins (T = 0.75), blended in chroma before converting back to RGB.
Test: **24.65 dB PSNR, MAE 0.0446, SSIM 0.937, ΔE 13.28** on all 5,794 test images.
These two files were trained on Kaggle and are kept in the team's model storage. They were not present on the machine that generated the sizes above.

### 6. Captioning, Transformer decoder on the frozen ResNet18

| | |
|---|---|
| What it is | Pre-LN Transformer decoder (3 layers, d = 512, 8 heads, 13.5 M parameters) over the 49 grid features of the frozen encoder. **Self-contained:** the file also holds the encoder weights, the vocabulary and the chosen decoding, so it needs no other file. |
| Trained with | `python -m src.cli train --task captioning --run-name transformer_resnet18` (config `configs/captioning.yaml`) |
| Recipe | 30 epochs of cross-entropy (label smoothing 0.1, AdamW 3e-4, cosine, best XE epoch 5), then self-critical sequence training on CIDEr-D (lr 2e-5, 5 samples per image, leave-one-out baseline) |
| Selected | SCST epoch 8, by val CIDEr-D. Decoding chosen on val: beam 3, length penalty 0.7 |
| Val | CIDEr-D 0.770, BLEU-4 0.668 |
| Test | **CIDEr-D 0.791, BLEU-4 0.680, METEOR 0.400, ROUGE-L 0.754** |
| Stored keys | `task`, `decoder_state_dict`, `decoder_config`, `encoder_spec` (encoder weights), `vocab` (1,190 tokens), `max_words`, `feature_dim`, `num_regions`, `image_size` (224), `decoding`, `val_metrics`, `config`, `epoch` |
| Used by | `predict/evaluate --task captioning` (default) |

`best_xe_model.pt` in the same folder is the cross-entropy model before SCST. It writes more varied captions (24 % unique on val) but scores lower (val CIDEr-D 0.691).

## Experiment checkpoints (kept for comparison)

| Path | What it is | Selected epoch | Val result |
|---|---|---:|---|
| `checkpoints/resnet18/resnet18_enhanced_cutmix/best_model.pt` | Enhanced ResNet18 with CutMix α = 1.0 instead of MixUp | 19 | 75.25 % acc, macro-F1 0.745 |
| `checkpoints/captioning/lstm_resnet18/best_model.pt` | Attention LSTM decoder on ResNet18, XE + SCST | SCST 14 | test CIDEr-D 0.750 |
| `checkpoints/captioning/transformer_scratch_v3/best_model.pt` | Transformer decoder on Scratch CNN V3, XE + SCST | SCST 3 | test CIDEr-D 0.778 |
| `checkpoints/captioning/lstm_scratch_v3/best_model.pt` | Attention LSTM on Scratch CNN V3, XE + SCST | SCST 14 | test CIDEr-D 0.729 |
| `checkpoints/captioning/*_xe_only/best_model.pt` | The two scratch-encoder decoders, cross-entropy only | 5 | test CIDEr-D 0.745 (Transformer), 0.729 (LSTM) |
| `checkpoints/scratch_cnn/experiment_01/best_model.pt` | Scratch CNN V1 (4 conv blocks, 0.44 M), batch 4, 20 epochs | 20 | 10.87 % acc, macro-F1 0.075 |
| `checkpoints/scratch_cnn/experiment_02/best_model.pt` | Scratch CNN V2 (residual, 1.28 M), batch 4, 20 epochs | 19 | 16.05 % acc, macro-F1 0.135 |
| `outputs/checkpoints/tuning/grid/trial_0.001_0.0001_False/best_model.pt` | Scratch CNN V2, best Milestone 1 grid-search trial (lr 1e-3, wd 1e-4, no augmentation, batch 8) | 20 | macro-F1 0.188 |
| `outputs/checkpoints/tuning/random/trial_0.001_0.0_False/best_model.pt` | Scratch CNN V2, best Milestone 1 random-search trial (lr 1e-3, wd 0) | - | macro-F1 0.169 |
| `outputs/resnet_tuning/checkpoints/resnet18_trial_10/best_model.pt` | ResNet18, best of the 10 Milestone 1 tuning trials (backbone lr 3e-5, head lr 3e-4, wd 1e-4, batch 8, 224 px) | 12 | 73.24 % acc, macro-F1 0.729 |

`checkpoints/scratch_cnn/best_model.pt` and `smoke_test.pt` are leftovers of the first pipeline checks and are not used.

## Loading a checkpoint in Python

```python
from src.models.loading import load_classifier          # checkpoints 1-3 and the experiment classifiers
loaded = load_classifier("checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt")
model, image_size = loaded.model, loaded.image_size      # eval mode, 384

from src.inference.captioner import Captioner            # checkpoint 6 (and the other caption runs)
captioner = Captioner.from_checkpoint("checkpoints/captioning/transformer_resnet18/best_model.pt")
```

`load_classifier` recognises the architecture from the file itself (V3 by its `architecture` key,
ResNet18 by its `encoder.backbone.*` weights) and refuses captioning or colorization files with a
clear error. The colorization pair is loaded by `src.evaluation.final_colorization`.
