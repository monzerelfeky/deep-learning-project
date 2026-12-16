# Team4 — From Pixels to Language

## Classification Release

Best official test accuracy: 82.72%
Best official test Macro-F1: 82.64%
Top-5 test accuracy: 95.88%

Dataset: CUB-200-2011
Classes: 200
Official test samples: 5794

## Final Classification System

The final system combines:

1. Stronger regularization ResNet18 (30% weight).
2. Bounding-box ResNet18 with multi-crop TTA (70% weight).

The ensemble requires ground-truth bounding boxes.
The standalone full-image model achieves 79.62% test accuracy, and 80.93% when it finds and zooms in on the bird
itself (--auto-crop, no bounding box needed).

## Environment Setup

Create a virtual environment using a compatible Python version.

Install PyTorch and torchvision appropriate for your CUDA or CPU environment,
then install the project dependencies:

    pip install -r requirements.txt

The original environment is recorded in environment/classification/. Checkpoints are distributed separately and are not committed to Git.

## Verify Models

    python verify_models.py

## Ensemble Inference

For a CUB image with a known filename:

    python predict_ensemble.py --image bird.jpg

For an image with a manually supplied bounding box:

    python predict_ensemble.py --image bird.jpg --bbox 20 30 200 180

Bounding-box format: x y width height.

For an arbitrary image without bounding-box annotations:

    python predict_ensemble.py --image bird.jpg --full-image-only

Or let the model find the bird and zoom in on it, which is more accurate and needs no box either
(docs/eda_findings.md, section 11):

    python predict_ensemble.py --image bird.jpg --auto-crop

## Training

Run commands from the repository root. No custom PYTHONPATH is required.
Give every run a new --run-name. A run stops if its history file already exists in outputs/training/, and without
--run-name all configs use the same default name.

Enhanced training:

    python -m src.training.train_resnet18_enhanced --mode finetune --run-name resnet18_enhanced_base

Bounding-box training:

    python -m src.training.train_resnet18_enhanced --config configs/transfer_bbox.yaml --mode finetune --run-name resnet18_enhanced_bbox_rerun

Stronger regularization training:

    python -m src.training.train_resnet18_enhanced --config configs/transfer_strong_regularization.yaml --mode finetune --run-name resnet18_enhanced_strong_regularization_rerun

## Experiment Results

Training histories and summaries: outputs/training/
TTA experiments: outputs/tta_validation/
Official test evaluation: outputs/final_evaluation/
Experiment tracking: mlruns/

## Milestone 2

Reuse the encoder from:

checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt

## Outstanding Work

- Grid Search and Random Search for the enhanced ResNet18. Both were already run for Scratch CNN V2, see outputs/comparison/.
- Milestone 2 colorization and captioning.
- Final unified CLI and remaining project documentation.
- Verify remaining Grad-CAM and benchmarking requirements.

The official test set has already been evaluated.
Any further tuning must use validation metrics exclusively.
