# Task 2.2: Image captioning

The captioning model takes the visual encoder trained for classification in Phase 1 and freezes it. Its grid features go into an autoregressive language decoder. We trained two decoders on two encoders and fine-tuned each with self-critical sequence training (SCST). Everything is scored on the test set with five text metrics and with diversity statistics.

**Best model: Transformer decoder on the ResNet18 encoder. Test CIDEr-D 0.791, BLEU-4 0.680, METEOR 0.400, ROUGE-L 0.754.**
The scores hide a limitation: almost every caption follows one template. See [What the numbers hide](#what-the-numbers-hide-template-collapse).

## 1. Pipeline

```
image 224x224 ──► frozen encoder ──► 7x7x512 grid ──► 49 region vectors ──► decoder ──► caption
                  (forward_features)                  (cached on disk)      LSTM / Transformer
```

| Part | Choice | Why |
|---|---|---|
| Encoder | ResNet18 `strong_regularization` (val acc 78.4%) and Scratch CNN V3 (test acc 68.0%), both **frozen** | The project asks for the Phase 1 encoder to be reused and frozen. Comparing the two shows how much encoder quality matters. |
| Visual input | 49 grid features `[49, 512]`, not one pooled vector | Lets the decoder attend to the head, wings or belly for each word (Show, Attend and Tell). |
| Feature cache | Extracted once, fp16, under `outputs/captioning/features/` | The encoder is frozen, so its output never changes. Training runs about 10x faster and one epoch takes about 25 s on an RTX 3060 Laptop. The cache key includes the checkpoint and the dataset fingerprint, so a new encoder can never reuse stale features. |
| Augmentation | Original and horizontally flipped image | Only 0.04% of captions mention left or right (EDA), so flipping does not change what a caption says. |
| Vocabulary | Words seen at least 5 times in train: 1,190 tokens with `<pad> <start> <end> <unk>` | Rare words (typos, one-off names) become `<unk>`. |
| Max length | 32 words. The 457 longer captions (0.9%) are dropped, not cut | 32 words is the 99th percentile. A cut caption would teach the model to stop mid-sentence. |

### Decoders (`src/models/captioning.py`)

| | Attention LSTM | Transformer |
|---|---|---|
| Design | Show, Attend and Tell: soft additive attention over the 49 regions, sigmoid gate, initial state from the mean feature | Pre-LN Transformer decoder: 3 layers, d=512, 8 heads, GELU, learned position embeddings for words and regions |
| Parameters | 5.7 M | 13.5 M |
| Regularisation | Dropout 0.5, doubly stochastic attention penalty (each region is attended to about once per caption) | Dropout 0.3, word embeddings tied to the output layer |

Both decoders share one interface (`forward` for teacher forcing, `init_state` and `step` for generation). Greedy decoding, beam search and SCST sampling therefore work for either model.

### Training (`src/training/train_captioning.py`)

1. **Cross-entropy stage, 30 epochs.** Teacher forcing with label smoothing 0.1, AdamW (lr 3e-4, weight decay 0.01), 1 warm-up epoch then cosine decay, mixed precision, gradient clip 2.0.
2. **Model selection on val CIDEr-D (greedy decoding), not on val loss.** Val loss keeps falling until epoch 16–21, but caption quality peaks at epoch 5 (figure below).
3. **SCST stage, up to 15 epochs** (Rennie et al. 2017). Training optimises the CIDEr-D score directly. Each step samples 5 captions per image and uses their leave-one-out mean as the baseline (Luo 2020). There is no separate critic network. The learning rate is 2e-5, and training stops after 4 epochs without improvement.
4. **Choosing the decoding.** Greedy, beam 3, beam 5, and beam 3 with no repeated trigrams are compared on val. The winner is saved in the checkpoint, so inference uses it automatically.
5. **Test set, evaluated once** with the chosen decoding.

Every run is tracked in MLflow (experiment `cub200-captioning`). It logs parameters, per-epoch metrics, the config and the final metrics.

### Metrics (`src/evaluation/caption_metrics.py`)

The official COCO caption evaluation code (`pycocoevalcap`) computes:

- BLEU-1 to BLEU-4, which count matching word sequences;
- METEOR, which also matches synonyms and word stems (it needs Java);
- ROUGE-L, the longest common subsequence with the references;
- CIDEr-D, a consensus score that weights rare words more than common ones.

All 10 reference captions of each image are used. We also report diversity:

- **unique %**: the share of test captions that appear only once;
- **novel %**: the share of generated captions that are not copied from a train caption;
- **words used**: how many different vocabulary words the model ever generates.

**CIDEr-D is the selection metric.** BLEU is inflated on this dataset: with 10 references per image, a generic sentence almost always matches one of them. A 60-step smoke test that wrote the same caption for every image already scored BLEU-4 0.37 but only CIDEr-D 0.07.

## 2. Results

Test set (5,794 images). Each model uses its val-chosen decoding.

| Encoder | Decoder | Stage | Decoding | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | **CIDEr-D** | unique % | novel % |
|---|---|---|---|---|---|---|---|---|---|---|
| **ResNet18** | **Transformer** | XE + SCST | beam 3 | 0.915 | **0.680** | 0.400 | 0.754 | **0.791** | 1.5 | 1.5 |
| ResNet18 | LSTM | XE + SCST | beam 3 | **0.917** | **0.680** | **0.402** | **0.755** | 0.750 | 1.8 | 1.3 |
| Scratch V3 | Transformer | XE + SCST | beam 5 | 0.915 | 0.678 | 0.401 | 0.755 | 0.778 | 2.0 | 1.8 |
| Scratch V3 | LSTM | XE + SCST | beam 5 | 0.916 | 0.666 | 0.394 | 0.749 | 0.729 | 1.8 | 2.6 |
| Scratch V3 | Transformer | XE only | beam 3 | 0.921 | 0.661 | 0.395 | 0.748 | 0.745 | 2.5 | 0.9 |
| Scratch V3 | LSTM | XE only | beam 5 | 0.918 | 0.674 | 0.398 | 0.753 | 0.729 | 1.4 | 0.3 |

Validation CIDEr-D with greedy decoding:

| Run | Best XE epoch | After SCST |
|---|---|---|
| Transformer, ResNet18 | 0.691 (epoch 5) | 0.770 (SCST epoch 8) |
| Transformer, Scratch V3 | 0.634 (epoch 5) | 0.744 (SCST epoch 3) |
| LSTM, ResNet18 | 0.554 (epoch 5) | 0.645 (SCST epoch 14) |
| LSTM, Scratch V3 | 0.574 (epoch 5) | 0.603 (SCST epoch 14) |

The XE-only rows come from earlier runs that stopped at epoch 11 with patience 6. They had the same configuration and the same best epoch (5).

### What we learn

1. **The Transformer beats the LSTM** on CIDEr-D with both encoders (+0.04 to +0.05 on test). It also does best with plain greedy decoding. The LSTM needs beam search to catch up: on val, beam search lifts it from 0.645 to 0.708.
2. **A better encoder helps, but less than expected.** Going from Scratch V3 to ResNet18 (68% to 78% classification accuracy) adds +0.013 test CIDEr-D for the Transformer and +0.021 for the LSTM. Most of the caption content is colours and parts that both encoders already capture.
3. **SCST gives the largest single gain.** The scratch Transformer's val CIDEr-D rises from 0.634 to 0.744, and its test CIDEr-D from 0.745 (XE only) to 0.778. For the scratch LSTM, SCST raised greedy val CIDEr-D but not its test score with beam search (0.729 in both). Beam search had already captured that gain.
4. **Beam size barely matters after SCST.** Greedy, beam 3 and beam 5 are within 0.003 val CIDEr-D for the Transformer. SCST makes the output distribution so peaked that the search has little left to find.

![training curves](../outputs/captioning/figures/training_curves.png)
![decoding strategies](../outputs/captioning/figures/decoding_strategies.png)

## 3. What the numbers hide: template collapse

The best model wrote only **87 different captions for 5,794 test images**, and **every one of them** follows one template:

| Count | Generated caption (Transformer, ResNet18) |
|---|---|
| 1,654 | this bird has wings that are brown and has a white belly |
| 881 | this bird has wings that are black and has a yellow belly |
| 631 | this bird has wings that are black and has a white belly |
| 281 | this bird has wings that are grey and has a white belly |

All 87 follow the frame "this bird has wings that are X and has Y", and three in four end in "... belly". Only 7.3% of the training captions use that frame (3,875 of 53,352), yet the model uses it 100% of the time. The reasons:

- **References are noisy and varied.** Each image has 10 captions written by different people about different parts. Against all 10, a safe sentence that gets wing and belly colour right scores higher than a specific sentence that risks a wrong detail.
- **Both cross-entropy and CIDEr-D reward that safety.** Cross-entropy learns the most common phrasing. SCST then pushes probability further onto whatever already scores well. On val, unique captions fell from 24% to 8% while CIDEr-D rose from 0.691 to 0.770.
- **The cross-entropy curves show the trade-off.** After epoch 5, greedy captions become more varied (50–60% unique) and val loss keeps improving, but CIDEr-D drops to about 0.45. With a frozen encoder of 68–78% accuracy, specific captions are often wrong.

The colour slots do follow the image. The examples figure shows a black bird with a red head, a black and yellow bird, and a black bird with a long neck. In those images the model really reads the bird. It just always says it in the same words.

![test examples](../outputs/captioning/figures/examples_transformer_resnet18.png)

The LSTM's attention maps show the decoder looking at the bird for content words ("wings", "brown", "bill"). For function words ("this", "has", "and") it looks at the background, which is the expected pattern.

![attention](../outputs/captioning/figures/attention_lstm_resnet18.png)

### If more variety is wanted

The repository holds a more varied model too: `best_xe_model.pt` (the cross-entropy stage before SCST) gives 24% unique val captions with greedy decoding. Ways forward, in order of expected value:

1. **Fine-tune the encoder's last block.** The task asks for a frozen encoder, so this would be an extra experiment.
2. **Add a diversity term to the SCST reward.** For example, penalise n-grams the model has already used often in the batch.
3. **Use a stronger encoder.** CLIP or ViT features, which the task does not allow for the main result.

## 4. How to run

```bash
# Train (cross-entropy stage, then SCST, decoding choice and one test evaluation). About 20 min on an RTX 3060 Laptop.
python -m src.training.train_captioning --config configs/captioning.yaml \
    --run-name transformer_resnet18 \
    --set encoder.checkpoint=checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt

# LSTM decoder instead
python -m src.training.train_captioning --config configs/captioning.yaml --run-name lstm_resnet18 \
    --set decoder.type=lstm encoder.checkpoint=checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt

# Caption one image (the checkpoint holds the encoder, vocabulary and decoding, so nothing else is needed)
python -m src.inference.captioner --checkpoint checkpoints/captioning/transformer_resnet18/best_model.pt \
    --image path/to/bird.jpg

# Figures and comparison table
python -m src.visualization.caption_plots \
    --runs checkpoints/captioning/transformer_resnet18 checkpoints/captioning/lstm_resnet18 \
           checkpoints/captioning/transformer_scratch_v3 checkpoints/captioning/lstm_scratch_v3 \
    --attention-run checkpoints/captioning/lstm_resnet18 --out outputs/captioning/figures

# Tests (29, CPU, about 3 s)
python -m pytest tests/test_captioning.py -q
```

From Python:

```python
from src.inference.captioner import Captioner
captioner = Captioner.from_checkpoint("checkpoints/captioning/transformer_resnet18/best_model.pt")
print(captioner.caption(pil_image))
```

METEOR needs Java on the PATH. Without Java, METEOR is skipped and the other metrics still run.

## 5. Files

| Path | Contents |
|---|---|
| `src/data/caption_data.py` | Vocabulary, training pairs, encoder loading (ResNet18 and Scratch V3), grid-feature cache |
| `src/models/captioning.py` | LSTM and Transformer decoders, greedy decoding, beam search |
| `src/training/train_captioning.py` | Training CLI: cross-entropy stage, SCST, decoding choice, test evaluation, MLflow |
| `src/training/scst.py` | CIDEr-D reward (checked against pycocoevalcap), sampling, SCST loss |
| `src/evaluation/caption_metrics.py` | BLEU, METEOR, ROUGE-L, CIDEr-D and diversity metrics |
| `src/inference/captioner.py` | `Captioner` class and inference CLI |
| `src/visualization/caption_plots.py` | Training curves, decoding comparison, examples, attention maps |
| `configs/captioning.yaml` | All hyperparameters |
| `outputs/captioning/runs/<run>/` | Config, per-epoch history, SCST history, final metrics, val decoding results |
| `outputs/captioning/figures/` | Figures and `comparison.md` / `comparison.csv` |
| `outputs/captioning/logs/` | Console logs |

Checkpoints are not committed (65–95 MB each). They are described in [checkpoints.md](checkpoints.md).
