# Benchmarking against published and pretrained models

This page compares each final model with an outside reference on the **official
CUB-200-2011 test split (5,794 images)**. Two kinds of reference are used:

- **Run by us**: an external pretrained model evaluated with our own code on the
  same images, inputs and metrics. These comparisons are exact.
- **Published**: numbers copied from papers. They use the same test split and the
  same metric name, but the training setup, input size, backbone and sometimes the
  metric implementation differ. Each table states those differences.

| Task | Our final model | Reference | Kind |
|---|---|---|---|
| Classification | ResNet18, 79.62 % top-1 | ResNet-50, B-CNN, NTS-Net, TransFG | Published |
| Colorization | Regression + colour-bin U-Net blend, ΔE 13.28 | DDColor (ICCV 2023), grayscale-as-output | Run by us |
| Captioning | Transformer decoder + SCST, CIDEr-D 0.791 | BLIP-base (zero-shot), Hendricks et al. 2016 | Run by us + published |

## Classification

All rows are top-1 accuracy on the 5,794 official test images. Higher is better.

| Method | Backbone | Input | Extra supervision at test time | Top-1 (%) |
|---|---|---|---|---:|
| Scratch CNN V3 (ours, no pretraining) | ResNet-style CNN, 11.4 M params | 224 | none | 67.98 |
| **ResNet18, strong regularisation (ours, final)** | ResNet18, 11.2 M params | 384 | none | **79.62** |
| ResNet18 + automatic crop (ours) | ResNet18 | 384 | none (two passes) | 80.93 |
| ResNet18 30/70 ensemble with boxes (ours) | ResNet18 ×2 | 384 | ground-truth bird box | 82.72 |
| Bilinear CNN [1] | VGG-D + VGG-M | 448 | none | 84.1 |
| ResNet-50 baseline, as reported in [2, 3] | ResNet-50, 23.9 M params | 448 | none | 84.5 |
| NTS-Net [2] | ResNet-50 + part navigator | 448 | none | 87.5 |
| TransFG [3] | ViT-B/16 (ImageNet-21k) | 448 | none | 91.7 |

**Reading the comparison.**

- Our final classifier is **4.9 points behind a plain ResNet-50** at 448 px. That
  model has about twice the parameters, sees 36 % more pixels per image
  (448² vs 384²), and is the usual fine-grained baseline. Two inexpensive steps
  close part of the gap without changing the backbone. The automatic crop adds
  1.3 points. The box ensemble adds 3.1 points, but it uses the dataset's bird
  boxes, so it is not comparable with rows that use labels only.
- **Methods built for fine-grained recognition gain another 3 to 7 points**. They
  either localise parts (NTS-Net) or use a large transformer pretrained on
  ImageNet-21k (TransFG). Neither was within the 6 GB GPU budget of this project:
  TransFG's ViT-B/16 at 448 px has about 86 M parameters and, with its overlapping
  patches, 1,369 tokens per image.
- **The scratch CNN reaches 68 % with no pretraining at all**. It has about the
  same size as ResNet18 (11.4 M vs 11.2 M parameters), so the 11.6-point gap to
  the pretrained ResNet18 measures what transfer learning buys on a dataset with
  about 30 training images per class. Part of the gap also comes from the
  smaller input (224 vs 384 px).
- All pretrained rows share one caveat. Some CUB test images also appear in
  ImageNet, so every ImageNet-initialised model, ours included, may score
  slightly higher than it would on unseen photos.

The ResNet-50, NTS-Net and TransFG numbers are copied from Table 1 of TransFG [3],
which in turn takes the first two from NTS-Net [2]. B-CNN is from [1].

## Colorization

Run by us on all 5,794 test images at 256 × 256, with the same grayscale inputs
and RGB targets for every row. DDColor [4] is the public `ddcolor_modelscope`
checkpoint, used without fine-tuning on CUB.

| Model | PSNR (dB) ↑ | MAE ↓ | SSIM ↑ | ΔE (CIE76) ↓ |
|---|---:|---:|---:|---:|
| Grayscale image as output (no colour) | 22.66 | 0.0587 | 0.928 | 17.95 |
| DDColor, pretrained [4] | 22.94 | 0.0518 | 0.919 | 15.20 |
| **Ours: 60/40 regression + colour-bin U-Net** | **24.65** | **0.0446** | **0.937** | **13.28** |

Our model leads on all four metrics: **+1.72 dB PSNR and 1.92 lower ΔE than
DDColor**. The comparison favours a model trained on birds, and DDColor was not
fine-tuned on CUB. DDColor produces more saturated, vivid colours. Pixel metrics
penalise a vivid colour that differs from the target more than a muted one. So
DDColor can look better on some birds while scoring worse on average. Full
details, examples and failure cases are in [colorization.md](colorization.md).

## Captioning

### BLIP-base, run by us

BLIP [5] is a vision-language model pretrained on 129 M image-text pairs. We ran
the public `Salesforce/blip-image-captioning-base` checkpoint without fine-tuning
on all 5,794 test images (384 px, beam 3, up to 40 new tokens). It was scored by
the same `caption_metrics` code and against the same cleaned references as our
model. It ran in two modes: unconditional, and prompted with "this bird has", the
most common opening of CUB captions.

| Model | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | Unique captions | Mean length |
|---|---:|---:|---:|---:|---:|---:|---:|
| BLIP-base, zero-shot | 0.444 | 0.076 | 0.132 | 0.324 | 0.034 | 26.0 % | 8.3 |
| BLIP-base, prompted "this bird has" | 0.460 | 0.195 | 0.198 | 0.472 | 0.157 | 11.2 % | 7.1 |
| **Ours: ResNet18 + Transformer + SCST** | **0.915** | **0.680** | **0.400** | **0.754** | **0.791** | 1.5 % | 12.0 |

BLIP writes fluent captions of a different kind. Unprompted, it describes the
**scene**: "a bird is flying over the ocean" or "a small bird perched on a tree
trunk". The single most frequent caption, "a small bird perched on a branch of a
tree", appears 721 times. CUB references describe **plumage and parts** instead:
"this bird has a white belly and breast with brown crown". The prompt moves BLIP
toward that style and raises CIDEr-D almost five-fold. Its captions stay short and
coarse, though: "this bird has brown feathers" (718 images) and "this bird has
black and white feathers" (658). The gap to our model therefore measures domain
and style more than visual understanding. Our decoder learned the CUB vocabulary
and sentence structure from 53,000 training captions. BLIP never saw them.

The table also shows what our scores cost. BLIP's zero-shot captions are 17 times
more varied than ours, and our model's 87 distinct captions all follow one
sentence frame (see [captioning.md](captioning.md#3-what-the-numbers-hide-template-collapse)).
N-gram metrics reward that safe frame.

### Published: Hendricks et al. 2016

Hendricks et al. [6] train LSTM caption models on the same CUB captions, with
features from a fine-grained classifier at 84 % accuracy. They report METEOR and
CIDEr on the standard CUB test split, shown here ×100:

| Model | METEOR | CIDEr |
|---|---:|---:|
| Definition (class-conditioned sentence model) [6] | 27.9 | 43.8 |
| Description (image-conditioned LSTM) [6] | 27.7 | 42.0 |
| Explanation-Label [6] | 28.1 | 44.7 |
| Explanation-Dis. [6] | 28.8 | 51.9 |
| Explanation, best model [6] | 29.2 | 56.7 |
| **Ours** | **40.0** | **79.1 (CIDEr-D)** |

The comparison is indicative only. Our numbers are clearly higher, but three
differences point in our favour:

- We report **CIDEr-D**; they report CIDEr. The two use different clipping and
  length penalties.
- They scored against **5 references per image**. We score against all of them
  (10 for 90 % of images), and more references raise n-gram metrics.
- **SCST directly optimises CIDEr-D**. Their models were trained with
  cross-entropy and a discriminative reward toward class-specific sentences.

Their "Description" model is the closest to ours: an image-conditioned LSTM
trained with cross-entropy. Our cross-entropy-only checkpoints reach CIDEr-D
0.729 to 0.745 on test (see [captioning.md](captioning.md)). So even before SCST,
our models score clearly above it on the same split.

## How to reproduce

```bash
# Classification: the final model on the test split
python -m src.cli evaluate --task classification

# Colorization: ours + grayscale baseline (+ DDColor when its repository is set up)
python -m src.evaluation.final_colorization test --out outputs/colorization/test_run --ddcolor-repo /path/to/DDColor

# Captioning: ours, then BLIP-base in a side environment with transformers<5
python -m src.cli evaluate --task captioning --split test
python -m src.evaluation.benchmark_blip export
python -m src.evaluation.benchmark_blip caption --prompt ""               # side environment
python -m src.evaluation.benchmark_blip caption --prompt "this bird has"  # side environment
python -m src.evaluation.benchmark_blip score
```

BLIP needs `transformers<5`, while the project's `datasets` needs `huggingface_hub>=1`,
which `transformers<5` does not accept. The caption stage therefore runs in a
separate virtual environment. That environment reuses the same PyTorch and imports
nothing from the project's data code. The export and score stages run in the main
environment, so the images and metrics are exactly the ones used for our model.

## References

1. T.-Y. Lin, A. RoyChowdhury, S. Maji. *Bilinear CNN Models for Fine-grained Visual Recognition.* ICCV 2015. arXiv:1504.07889.
2. Z. Yang et al. *Learning to Navigate for Fine-grained Classification (NTS-Net).* ECCV 2018. arXiv:1809.00287.
3. J. He et al. *TransFG: A Transformer Architecture for Fine-grained Recognition.* AAAI 2022. arXiv:2103.07976.
4. X. Kang et al. *DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders.* ICCV 2023.
5. J. Li, D. Li, C. Xiong, S. Hoi. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.* ICML 2022. arXiv:2201.12086.
6. L. A. Hendricks et al. *Generating Visual Explanations.* ECCV 2016. arXiv:1603.08507.
