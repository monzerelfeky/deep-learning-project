# Task 1.1: Data understanding, EDA, cleaning and augmentation

Dataset: **CUB-200-2011 with captions** (Hugging Face `Multimodal-Fatima/CUB_train` and `Multimodal-Fatima/CUB_test`).
The numbers in sections 1-10 come from `outputs/eda/summary.json` and the tables in `outputs/eda/tables/`. Sections 11 and 12
use `outputs/auto_crop/`, `outputs/error_analysis/` and `outputs/training/`. To reproduce sections 1-10:

```bash
pip install -r requirements.txt
python -m src.data.eda --out outputs/eda --fetch-cub-meta
```

`--fetch-cub-meta` downloads five small text files from the official CUB release into `data/CUB_200_2011/`
(the bounding boxes and the official split). It streams the 1.1 GB archive once and keeps only those files.
Without them, everything runs except the bounding-box analysis and the official-split check.
The first run decodes all 11,788 images and caches the per-image statistics, which takes a few minutes; later runs take seconds.

All choices that affect training (normalization, vocabulary, `min_freq`, augmentation evidence) are computed on the
**training split only**. The test set is never used to make a decision. Normalization and the vocabulary use the exact
training partition the models train on (`configs/split_indices.json` minus the exclusions in `configs/data.yaml`), so
validation images do not influence them either.

The EDA loads the data with the same pipeline code the models use (`src/data/dataset.py`, `src/data/splitting.py`,
`src/data/captions.py`), at the Hugging Face revisions pinned in `configs/data.yaml`. Its own per-image statistics are
still computed on the raw, unaugmented files.

Sections 1-8 look at the data before training. Sections 9-12 were added after the models were trained: they measure
what the preprocessing does to the birds and where the models still go wrong.

---

## In simple terms

**EDA** means looking at the data before trusting it. **Preprocessing** means turning each photo into what the model
needs, based on what the EDA found.

| EDA step (`--steps`) | The question it answers | What we learned | What we did about it |
|---|---|---|---|
| `inspect` | Is the data what it claims to be? | Same split and labels as the official CUB release | Results can be compared with published ones |
| `classes` | Does every species have enough photos? | Training is balanced (29-30 each), the test set is not (11-30) | No class weights; report macro-F1 next to accuracy |
| `images` | What do the photos look like? | Mostly 500 × 375, 9 are gray, colors differ from ImageNet | Convert all to RGB; use our own color statistics for the scratch CNN |
| `quality` | Are there broken or repeated photos? | None broken, but 3 training photos are copies of test photos | Removed those 3 from training |
| `captions` | Are the descriptions usable? | Some repeats, junk and broken characters | Clean the captions, keep words seen at least 5 times |
| `augment` | Which random changes are safe for birds? | The usual random crop often loses the bird, and changing hue changes the species | Gentler crops, no hue change |
| `resolution` | How big is the bird when the model sees it? | Cropping to the box and then to the center cuts many birds twice | A square crop that keeps the whole bird |
| `policies` | What do the training photos really look like? | `strong` sometimes inverts colors or turns the bird far over | Tested a gentler policy, `bird_safe`: no clear winner |

---

## 1. Load and inspect

| Check | Result |
|---|---|
| Rows | 5,994 train / 5,794 test, 5 columns: `image`, `description`, `label`, `file_name`, `id` |
| Classes | 200 (`label` is a ClassLabel); the same 200 names in both splits |
| `id` column | Just the row number inside each split (0 to n-1), so it cannot be used to check for leakage. `file_name` is the real key |
| File names in both train and test | 0 |
| Label vs species in the file name | 0 mismatches |
| Split and labels vs the official CUB release | 0 differences for all 11,788 images |

**Decision:** the Hugging Face split is the official CUB split, so test results can be compared with published results.

![Sample images](../outputs/eda/figures/01_sample_grid.png)

## 2. Class distribution

![Class distribution](../outputs/eda/figures/02_class_distribution.png)

| | Train | Test |
|---|---|---|
| Images per class | 29–30 (194 classes have 30, 6 have 29) | 11–30 (mean 29.0) |
| Max / min ratio | 1.03 | 2.73 |
| Smallest classes | — | Least Auklet 11, Crested Auklet 14, Spotted Catbird 15, Rhinoceros Auklet 18, Whip poor Will 19 |

![Smallest classes](../outputs/eda/figures/02_smallest_classes.png)

**Decisions:**
- Training data is balanced, so we use no class weights and no oversampling.
- The test set is imbalanced. Plain accuracy gives more weight to classes with more test images, so we report **macro-F1** alongside accuracy.
- Validation is a **stratified 10% split of train** (fixed seed), and the test set stays untouched. That gives about 600 images, only 2–3 per class, so per-class validation scores are noise. Validation is used for overall accuracy and macro-F1 only.
  The split is saved in `configs/split_indices.json`; after the leakage exclusions (Section 4) the models use
  5,393 training images (26–27 per class) and 598 validation images (2–3 per class).

## 3. Images

![Image sizes](../outputs/eda/figures/03_image_sizes.png)

| Property | Result |
|---|---|
| Decode errors | 0; all files are JPEG |
| Modes | 11,780 RGB, **8 single-channel (L)** (4 train, 4 test) |
| Size | Width median 500 px, height median 375 px; the longer side is almost always 500 px |
| Aspect ratio | Median 4:3; 77% landscape, 20% portrait, 3% square |
| Shorter side | Median 357 px; **148 images (1.3%) are below 224 px** |

![Image quality](../outputs/eda/figures/03_image_quality.png)

| Statistic (what it measures) | Median | Range |
|---|---|---|
| Brightness: mean gray level, 0–1 | 0.48 | 0.08–0.96 |
| Contrast: standard deviation of the gray level | 0.17 | 0.03–0.41 |
| Sharpness: variance of the Laplacian; low = few edges = blurry | 517 | 16–14,362 |
| Colorfulness (Hasler & Süsstrunk): spread and strength of color; 0 = gray | 34 | 0–133 |

**Grayscale images.** 9 images are truly black-and-white (5 train, 4 test): the 8 single-channel files, plus one RGB file
whose three channels are identical (California Gull, train #1743). They are listed in `tables/grayscale_images.csv`.
An image counts as grayscale when no pixel has more than 10 levels (out of 255) between its largest and smallest channel.
Section 7 explains why this replaced the original check.

![Grayscale images](../outputs/eda/figures/03_examples_grayscale.png)

**Low-quality images.** We looked at the blurriest, darkest, least colorful and smallest images
(`figures/03_examples_*.png`). The birds stay identifiable in all of them, so they are real variation that the model has
to handle at test time, and we keep them.

**Normalization** (computed on train only, at 256×256):

| | Mean (R, G, B) | Std (R, G, B) |
|---|---|---|
| CUB train, all 5,994 images | 0.4856, 0.4994, 0.4324 | 0.2272, 0.2226, 0.2613 |
| **CUB training partition, 5,393 images (used by the pipeline)** | **0.4849, 0.4990, 0.4324** | **0.2271, 0.2225, 0.2613** |
| ImageNet | 0.485, 0.456, 0.406 | 0.229, 0.224, 0.225 |

Green is higher and blue lower than ImageNet, which fits outdoor photos full of foliage.

**Decisions:**
- Call `.convert("RGB")` on every image.
- Keep the 9 grayscale images for classification and **exclude them from colorization** (listed under
  `colorization_exclude` in `configs/data.yaml`).
- Normalize the scratch CNN with the CUB statistics of the training partition (`CNN_MEAN`/`CNN_STD` in
  `src/data/transforms.py`), and ResNet18 with the ImageNet statistics it was pretrained with.
- Keep low-quality images. Upsampling the 148 small images to 224 px is fine.

## 4. Data quality

| Check | Result |
|---|---|
| Decode errors | 0 |
| Missing labels, file names or descriptions | 0 |
| Exact duplicates (identical file bytes) | 1 pair: Pigeon Guillemot train #1712 = #1731 |
| Near-duplicates (dHash; candidate pairs at ≤2 / ≤4 / ≤6 bits) | 8 / 8 / 12 |
| Candidates checked by eye at ≤6 bits | **9 real duplicates, 3 false positives** |

A **difference hash** (dHash) shrinks an image to 9×8 gray pixels and records whether each pixel is brighter than its
right-hand neighbour. That gives 64 bits that describe the layout of the image and barely change when the image is resized
or recompressed. The **Hamming distance** counts the bits that differ between two hashes; for all pairs at once it is
computed as |a| + |b| − 2·a·b. Different birds photographed the same way, for example small and centered on a plain
background, can also hash alike, so every candidate pair was checked by eye. The verdicts are kept in
`configs/eda/near_duplicate_review.csv` and shown on the figure. A distance of 6 bits is used because 4 bits misses a
real train/test duplicate (the Marsh Wren pair, at distance 6).

![Near-duplicates with verdicts](../outputs/eda/figures/04_near_duplicates.png)

| Finding | Pairs | Decision |
|---|---|---|
| **Train/test leakage** | Bronzed Cowbird train #774 / test #661, Prothonotary Warbler train #5277 / test #5115, Marsh Wren train #5903 / test #5696 | **Drop the 3 train copies** (`tables/leakage_train_to_drop.csv`, applied from `exclusions.train_leakage` in `configs/data.yaml`). The saved split had put #774 and #5277 in validation and #5903 in train; they are removed after the split is loaded, so validation would otherwise have contained 2 test photos. Never drop the test copy, so the test set stays the same as in published work |
| Same photo with two labels | Chuck will Widow test #565 = Whip poor Will test #2974 | At least one label is wrong. Both are in test, so we leave them and report it as label noise |
| Duplicates within train | Pigeon Guillemot (exact), Laysan Albatross #46/#57, Swainson Warbler #5315/#5333 | Optional: keep one copy of each |
| Duplicates within test | Red legged Kittiwake, Brewer Sparrow, Summer Tanager | Leave as they are |

**Overlap with ImageNet.** The CUB homepage warns: *"Images in this dataset overlap with images in ImageNet. Exercise
caution when using networks pretrained with ImageNet (or any network pretrained with images from Flickr) as the test set
of CUB may overlap with the training set of the original network."* So an ImageNet-pretrained ResNet18 may already have
seen some CUB test birds. This can inflate transfer-learning accuracy, and the benchmark discussion has to say so.

## 5. Captions

| Check | Result |
|---|---|
| Captions per image | Exactly 10 for all 11,788 images |
| Empty lines | 1 per image, from a trailing `\n` |
| Length (train, after cleaning) | Median 14 tokens; 90th percentile 21, 95th 24, 99th 32; max 66 |
| Duplicate captions within an image | 1,312, spread over 1,189 images; after removing them every image keeps 7–10 captions |
| Template captions across images | For example, "this bird has wings that are brown and has a white belly" appears 601 times; 1,606 distinct train captions are used more than once |
| Broken spaces | 56 captions have every space replaced by a pair of U+FFFD characters (1,700 characters in total) |
| Junk captions | 3 captions of 1–3 tokens ("this", "the colorful bird") |
| Characters removed by cleaning | Mostly `,` (103k), `.` (93k), `-` (3.8k), `'` (3.3k) |

![Caption lengths](../outputs/eda/figures/05_caption_lengths.png)

**Vocabulary.** The vocabulary is built from train only. To choose `min_freq` without touching test, we count words in
the model-ready captions (`clean_captions`, steps 1–3 below) of the **training partition** and measure how many tokens of
the **validation partition** would become `<unk>`. Both partitions come from the canonical split manifest, so this is
the vocabulary the decoder will actually get. The split is by image, because the 10 captions of one image are
near-paraphrases.

| min_freq | Words kept | Train tokens covered | Validation tokens that become `<unk>` |
|---|---|---|---|
| 1 | 3,882 | 100% | 0.20% |
| 2 | 2,113 | 99.78% | 0.30% |
| 3 | 1,564 | 99.65% | 0.39% |
| **5** | **1,186** | **99.49%** | **0.54%** |
| 10 | 842 | 99.22% | 0.81% |
| 20 | 577 | 98.77% | 1.22% |

![Vocabulary vs min_freq](../outputs/eda/figures/05_vocab_threshold.png)

**Typos.** We flagged rare words (seen at most twice) that are one edit away from a common word (Norvig's edit distance):
744 candidates, listed in `tables/typo_candidates.csv`. Most are real typos ("brast", "witrh", "blakc"), but many are real
words that happen to be one letter away from a common one ("true"→"tree", "nail"→"tail", "seal"→"teal"). Correcting them
automatically would damage real words. Because every candidate is rare, `min_freq` turns the real typos into `<unk>` anyway.

**Spelling variants.** "grey" appears 10,563 times and "gray" 6,953 times: one color split over two tokens (see the color-word chart).

![Color words](../outputs/eda/figures/05_color_words.png)

**Decisions (caption preprocessing, in order):**
1. Split `description` on `\n`, strip each line, and drop empty lines.
2. Lowercase; remove apostrophes ("bird's" → "birds"); replace every other character outside `[a-z0-9 ]` with a space (this also repairs the 56 broken captions); collapse repeated spaces.
3. Drop exact duplicate captions within an image, and captions with fewer than 4 tokens.
4. Optional: map "grey" → "gray". If we do, apply it to the evaluation references too.
5. Build the vocabulary from the training partition with **`min_freq = 5`** (1,186 words + `<pad>`, `<start>`, `<end>`, `<unk>`). Words seen 3–4 times are too rare for a decoder to learn and still include typos ("thraot", "eblly").
6. **`max_len = 26`**: the 95th percentile (24) plus `<start>` and `<end>`. About 5% of captions are truncated. On the model-ready captions of the training partition the 95th percentile is 25, because 5.03% of them are longer than 24 tokens (4.99% over the whole train split); `max_len = 26` still truncates about 5%, so it is kept.
7. Do not correct typos.

Steps 1–3 are `clean_captions()` in `src/data/captions.py`; the raw `description` is never modified. Over all
11,788 images they turn 117,880 raw captions into 116,565: 3 are dropped for having fewer than 4 tokens and 1,312 as
repeats within an image, leaving 7–10 captions per image. Steps 5–6 are `build_vocabulary()`, `MIN_FREQ` and `MAX_LEN`
in the same module.

Template captions are a risk for Milestone 2: a decoder can score well on BLEU by repeating generic templates.
Generated captions should therefore be read by a person as well as scored.

## 6. Augmentation

The official bounding boxes show how much of each training image the bird fills: a median of **32%** (5th percentile 11%,
95th percentile 69%), and under 10% in 3.4% of images. We simulated torchvision's `RandomResizedCrop` sampling
(10 crops per training image) and measured how much of the bird each crop keeps:

| Crop scale lower bound | Bird visible, on average | Crops with less than half the bird |
|---|---|---|
| 0.08 (torchvision default) | 64% | **33%** |
| 0.25 | 76% | 15% |
| 0.4 | 84% | 4.1% |
| **0.6** | **93%** | **0.22%** |
| 0.8 | 99% | 0% |

![Bird size and crops](../outputs/eda/figures/06_bird_size_and_crops.png)

For validation and test, the center crop was compared the same way:

| Validation/test transform | Bird visible, on average | Whole bird inside | Less than half the bird |
|---|---|---|---|
| `Resize(256)` + `CenterCrop(224)` | 89% | 33% of images | 0.2% |
| **`Resize(224)` + `CenterCrop(224)`** | **94%** | **54% of images** | **0.03%** |

Evidence from the captions (train only):
- **0.04%** of captions mention left or right, so a horizontal flip does not contradict them.
- **97.6%** of captions name a color, so color describes the species.

![Proposed augmentations](../outputs/eda/figures/06_augmentation_proposed.png)
![Rejected augmentations](../outputs/eda/figures/06_augmentation_rejected.png)

**Decisions:**

| Augmentation | Decision | Why |
|---|---|---|
| `RandomResizedCrop(224, scale=(0.6, 1.0))` | Use | At 0.6 only 0.22% of crops lose more than half the bird; at the default 0.08, 33% do, and some crops show only a branch |
| `RandomHorizontalFlip()` | Use | Birds look the same mirrored; only 0.04% of captions mention left or right |
| `RandomRotation(15)` | Use | Small tilts of camera or perch. Rotation leaves black corners, so the angle stays small |
| `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)` | Use | Lighting varies a lot between photos (brightness 0.08–0.96) |
| Hue jitter | **Reject** | A hue shift turns a yellow warbler green, which makes it look like another species, contradicts the captions (97.6% name a color), and corrupts colorization targets |
| Vertical flip | **Reject** | Upside-down birds never occur in the data |
| Validation/test | `Resize(224)` + `CenterCrop(224)` + normalize | No augmentation: evaluation must use real, unmodified images |

## 7. What did not work, and what we changed

1. **Grayscale check, first version.** The original script flagged an image as gray when its *mean* difference between
   color channels was below 2.0. That flagged 70 images, but most were color photos of gray birds on a large gray sky or
   sea: the red legs of a kittiwake or the crest of a woodpecker barely move a mean over the whole image. Lowering the
   threshold to 0.1 fixed those, but it still flagged a black-and-white Mockingbird photo with a hand-colored orange eye
   (0.09% of its pixels), because its mean was even lower than that of a fully gray photo. That photo has real color, so it
   should be colorized. **Fix:** test the most colorful pixel instead of the mean (`max_chroma`). Gray photos score 0–4,
   the Mockingbird scores 105, and the least colorful real photos start at 11.
2. **A stale figure.** When a run found no grayscale images, the plotting helper returned without touching the file, and
   the grid from the previous run stayed on disk looking current. **Fix:** delete the file when there is nothing to plot.
3. **Near-duplicate threshold.** The default of 4 bits missed a real train/test duplicate at 6 bits. At 6 bits the figure
   showed false positives next to real duplicates with no way to tell them apart. **Fix:** a threshold of 6 bits plus a
   hand-written review file whose verdicts appear on the figure and in the tables.
4. **`min_freq` chosen on test.** The original script measured `<unk>` on test captions to choose `min_freq`, which lets
   test data influence a training choice. **Fix:** measure it on a held-out 10% of the train images. The augmentation
   evidence from captions was also moved to train only.
5. **Smallest-classes plot.** Ranking classes by training count was nearly arbitrary, because train has 29–30 images per
   class everywhere; the real shortfall is in test. **Fix:** rank by train + test.
6. **Center crop.** We first recommended `Resize(256)` + `CenterCrop(224)`, the ImageNet convention. The bounding-box
   analysis showed it cuts part of the bird in two thirds of images. **Fix:** `Resize(224)` + `CenterCrop(224)`.
7. **Shared ids.** All 5,794 test ids also appear in train, which looked like leakage until we saw that `id` is only the
   row number. The summary now records this, and leakage is checked with `file_name`.
8. **`min_freq` on a different split.** The held-out 10% used to choose `min_freq` was a random sample drawn by the EDA,
   not the validation partition the models use, and the vocabulary counted every train image. **Fix:** the table in
   Section 5 is recomputed on the canonical partitions, with the pipeline's own caption cleaning. The vocabulary at
   `min_freq = 5` shrinks from 1,241 to 1,186 words; the `<unk>` rate barely moves (0.58% → 0.54%), so `min_freq = 5`
   stays.

## 8. Summary: finding → evidence → recommendation

| # | Finding | Evidence | Recommendation | For |
|---|---|---|---|---|
| 1 | Hugging Face split = official CUB split | 0 split or label differences over 11,788 images | Results are comparable with published work | Evaluation |
| 2 | Train balanced, test imbalanced | Train 29–30 per class; test 11–30 | No class weights; report macro-F1 with accuracy | Classification, Evaluation |
| 3 | Validation must come from train | Test is reserved for final evaluation | Stratified 10% of train, fixed seed | Preprocessing |
| 4 | 8 single-channel images | `modes` in the summary | `.convert("RGB")` when loading | Preprocessing |
| 5 | 9 grayscale images | `tables/grayscale_images.csv` | Keep for classification, exclude from colorization | Preprocessing, Milestone 2 |
| 6 | Images are mostly 4:3; 1.3% under 224 px | Size histograms | Train: `RandomResizedCrop(224, scale=(0.6, 1))`; val/test: `Resize(224)` + `CenterCrop(224)` | Preprocessing |
| 7 | CUB colors differ from ImageNet | Train mean and std | Scratch CNN: CUB train stats; ResNet18: ImageNet stats | Preprocessing |
| 8 | 3 train images also in test | Checked by eye | Drop train #774, #5277, #5903 | Preprocessing |
| 9 | One photo labeled as two species | Test #565 = #2974 | Report as label noise; leave test as is | Evaluation |
| 10 | CUB overlaps ImageNet | CUB homepage warning | Mention in the transfer-learning comparison and the benchmark | Evaluation, Benchmarking |
| 11 | Captions need cleaning | Trailing `\n`, 1,312 duplicates, 56 broken captions, 3 junk | The 7-step caption preprocessing in Section 5 | Preprocessing, Milestone 2 |
| 12 | Vocabulary and length | `min_freq` table; length percentiles | `min_freq = 5`, `max_len = 26`, vocabulary from train only | Milestone 2 |
| 13 | Color identifies the species | 97.6% of captions name a color; a hue shift changes the species | No hue jitter | Preprocessing |
| 14 | Default crop loses the bird | 33% of crops keep less than half of it | Crop scale lower bound 0.6 | Preprocessing |

## 9. How big is the bird when the model sees it?

`python -m src.data.eda --steps resolution`. Measured on the 5,994 training photos with the official boxes, using the
crop functions of the pipeline itself.

| | 224 px input (Scratch CNN) | 384 px input (enhanced ResNet18) |
|---|---|---|
| Bird size: side of a square with the same area, median | 148 px | 253 px |
| Cells of the last feature map that cover the bird, median | 21 | 63 |
| Photos that have to be enlarged to fit | 1.2% | 72.3% |

At 384 px the network describes the bird with three times as many cells. Most photos are smaller than 384 px on their
shorter side, so they are enlarged to get there. We did not train the same model at both sizes, so we can't say how much
of the ResNet18's accuracy comes from the larger input.

| Crop | Bird kept, on average | Photos that lose over a quarter of the bird |
|---|---|---|
| Full photo, then center crop | 94% | 3.4% |
| Box crop, then center crop (the bounding-box ResNet18) | 87% | **21.8%** |
| Square crop around the box (`crop_square`) | 100% | 0% |

![Bird size and crops](../outputs/eda/figures/07_resolution.png)

**Finding:** the bounding-box model cuts the bird twice. Most boxes are not square, so the center crop that follows removes
part of the bird: the sides of wide boxes, or the top and bottom of tall ones.
**Decision:** use `crop_square` for new work. The existing bounding-box model keeps its old crop, because it was trained
with it.

## 10. What the training photos really look like

`python -m src.data.eda --steps policies`. These pictures and numbers come from the real `get_transforms` policies, not
from a copy of them.

![Training policies](../outputs/eda/figures/08_policies.png)

| Policy | Used by | Black area, average | Images that are over 10% black | Images with a clear color shift |
|---|---|---|---|---|
| `basic` | ResNet18, early CNNs | 5.6% | 1.4% | 1.0% |
| `strong` | Scratch CNN V3 | 5.5% | **21.3%** | **8.3%** |
| `bird_safe` | Experiment | 0% | 0% | 1.7% |

A clear color shift means that the share of red, green or blue in the photo's average color moves by more than 5 points.
Brightness alone does not count. This is a low estimate, because colors can change in one part of a photo without moving
the average. It uses 300 photos per policy, so the small difference between `basic` and `bird_safe` means nothing.

**Finding:** `strong` breaks two of our own rules from Section 6. Its TrivialAugment step can rotate a photo by up to 135°
(about 6% of images turn by more than 15°), and Solarize inverts bright colors, so a yellow warbler can turn blue.
Most of the color shifts come from Equalize and Solarize.
**Decision:** `strong` stays the default for Scratch CNN V3, because it gave our best result on the test set. `bird_safe`
keeps its crops and erasing but follows the rules: at most 15° of rotation, mirrored edges instead of black corners, and
no inverted colors. Section 12 has the comparison.

## 11. Letting the model find the bird

The best ensemble (82.72% on test) needs a box drawn by a person, which a new photo doesn't have. So we let the model
draw its own:

1. **Look** at the full photo.
2. **Find the bird:** the last feature map is strongest where the network sees a bird. Take the largest strong region.
3. **Zoom in** with a square crop around it.
4. **Look again**, and average the two answers.

It is one model, `resnet18_enhanced_strong_regularization`, and it never saw a human-drawn box.
Code: `src/data/localization.py` and `src/evaluation/auto_crop.py`. Settings: `configs/auto_crop.yaml`.

| 598 validation photos | Accuracy | Macro-F1 |
|---|---|---|
| Full photo only | 78.4% | 0.778 |
| Automatic crop only | 80.4% | 0.800 |
| **Both, averaged** | **81.1%** | **0.806** |
| Control: zoom into the center instead of the bird, averaged the same way | 77.6% | - |
| For comparison: the ensemble with human boxes | 80.8% | 0.804 |

The gain is +2.7 points (95% interval +1.0 to +4.4): 22 photos fixed and 6 broken. The control shows that it comes from
finding the bird, not from zooming: the automatic crop beats the center zoom by 3.5 points.

**On the test set** (5,794 photos, scored once, after the settings were fixed):

| | Accuracy | Macro-F1 | Needs a human-drawn box |
|---|---|---|---|
| Full photo only | 79.62% | 0.796 | No |
| **Full photo + automatic crop** | **80.93%** | **0.809** | **No** |
| Ensemble of two models | 82.72% | 0.826 | Yes |

The gain is +1.3 points (95% interval +0.8 to +1.8): 154 photos fixed and 78 broken. It is smaller than on validation,
as expected, partly because the settings were picked there. The automatic crop closes about 40% of the gap to the
ensemble that needs human boxes. The test set had already been used to score earlier models, including the full-photo
model in this table.

**Limits**
- The settings are the best of about ten that we tried on validation, so the validation score is a little optimistic.
  They were fixed in `configs/auto_crop.yaml` before the test set was used.
- The boxes are rough: they overlap the human-drawn ones by 0.56 on average (1 would be identical).
- It takes three passes through the network instead of one.
- If the square is larger than the photo's shorter side, the crop is slightly stretched. This happens in about a quarter
  of the photos.

## 12. Where the model still goes wrong

`python -m src.evaluation.error_analysis`, on validation photos. Only the first table uses the test set.

**Small birds gain the most from the automatic crop.** On validation, the quarter of photos in which the bird fills the
least space goes from 74% to 83%. That is only 14 photos fixed and 1 broken, so we checked it afterwards on the saved test
predictions. The direction is the same, but the gain is about a third of the size:

| How much of the photo the bird fills (test set) | Full photo | With automatic crop | Gain in points (95% interval) |
|---|---|---|---|
| **Smallest quarter** | 75.4% | 78.4% | **+3.0** (+1.6 to +4.4) |
| Second quarter | 79.8% | 81.3% | +1.5 (+0.6 to +2.5) |
| Third quarter | 82.4% | 82.3% | -0.1 (-0.9 to +0.7) |
| Largest quarter | 80.9% | 81.7% | +0.8 (0.0 to +1.7) |

The figure shows validation:

![Accuracy by bird size](../outputs/error_analysis/accuracy_by_bird_size.png)

**More than half of the mistakes are between related birds.** With the automatic crop, 65 of the 113 errors (58%) are
between species whose names end in the same word, such as two sparrows. Flycatchers are the hardest large group: 11 of 21 photos are wrong.

![Most frequent mix-ups](../outputs/error_analysis/confused_species.png)

**Color matters a lot.** On the same photos in black and white, accuracy falls from 78.4% to 36.8% (39.1% with the
automatic crop). This supports the "no hue change" rule, and it matters for colorization: an encoder trained on color
photos works much worse on gray input.

### Does `bird_safe` train a better model?

We trained Scratch CNN V3 once more with the same settings and seed, and `bird_safe` instead of `strong`. The run used a
Kaggle T4 GPU with 4 loading workers instead of 6, so the random draws differ too. The test set was not used. Results:
`outputs/training/scratch_v3_bird_safe/` (its `config.yaml` still says `run_name: scratch_v3_final`, because the new name
was given on the command line).

| Scratch CNN V3 | Best validation accuracy | Macro-F1 | Best epoch | Training accuracy at the end |
|---|---|---|---|---|
| `strong` | 65.7% | 0.650 | 177 | 91.9% |
| `bird_safe` | 68.1% | 0.673 | 146 | 99.4% |

**There is no clear winner.** Before training, we decided that a win needs a gap of at least 5 points and a 95% interval
that excludes zero, because one run each on 598 photos can't reliably show less. Here the gap is 2.3 points, with an interval of -0.5 to
+5.4: `bird_safe` alone is right on 46 photos, `strong` alone on 32. Over the last 50 epochs the average gap is 1.5
points. `strong` therefore stays the default, and its 67.98% stays the test result of the scratch CNN.

With `bird_safe`, validation accuracy stops improving after epoch 146 and training accuracy reaches 99%. A likely
explanation is that its milder photos are easier to memorize. We see no sign that following the EDA rules hurt, so it is
worth another test, with several seeds and stronger regularization.

### Every choice and its measured effect

Validation accuracy on the same 598 photos, unless noted. A difference under about 5 points between two separate
training runs can be luck.

| Finding | Choice | Measured effect | Keep it? |
|---|---|---|---|
| Accuracy is lowest for small birds (test: 75.4%) | Automatic crop | 78.4% → 81.1% (test: 79.6% → 80.9%) | Yes |
| The ResNet18 was trained at 384 px | Feed it 384 px, not 224 px | 71.1% at 224 px, 78.4% at 384 px* | Yes. Use the size a model was trained on |
| The scratch CNN was too small and trained too briefly | Larger network and batches, longer training, `strong` augmentation, Mixup and CutMix | 16.1% (20.9% after tuning) → 65.7%, all changes together | Yes |
| `strong` breaks two EDA rules | `bird_safe` | 65.7% → 68.1%, one run each: no clear winner | Not yet. `strong` stays the default |
| In short tuning runs, a higher learning rate learned faster | Tuned settings ([tuning.md](tuning.md)) | 65.7% → 65.9%, one run each: a tie | No. Faster at first, not better at the end |
| Human-drawn boxes center the bird | Ensemble with a bounding-box model | 78.4% → 80.8% | Only when boxes are available |
| Looking at the center more closely | Center zoom, averaged with the full photo | 78.4% → 77.6%* | No |
| Several views of the same photo | Flip, and five crops with flips | 78.4% → 77.9% and 77.4% | No |

\* One-off checks, run twice with the same result. There is no script for them in this repository.

## References

- C. Wah, S. Branson, P. Welinder, P. Perona, S. Belongie. *The Caltech-UCSD Birds-200-2011 Dataset.* Caltech Technical Report CNS-TR-2011-001, 2011. https://www.vision.caltech.edu/datasets/cub_200_2011/
- S. Reed, Z. Akata, H. Lee, B. Schiele. *Learning Deep Representations of Fine-Grained Visual Descriptions.* CVPR 2016 (the ten captions per image).
- D. Hasler, S. Süsstrunk. *Measuring Colourfulness in Natural Images.* Proc. SPIE 5007, 2003.
- J. L. Pech-Pacheco, G. Cristóbal, J. Chamorro-Martínez, J. Fernández-Valdivia. *Diatom Autofocusing in Brightfield Microscopy: a Comparative Study.* ICPR 2000 (variance of the Laplacian as a sharpness measure).
- N. Krawetz. *Kind of Like That.* The Hacker Factor Blog, 2013 (difference hash).
- P. Norvig. *How to Write a Spelling Corrector.* 2007 (one-edit candidates).
