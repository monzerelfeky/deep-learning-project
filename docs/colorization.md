# Colorization

EXP-10 takes a single image and predicts color from its luminance. It blends
60% EXP-04 with horizontal flip averaging and 40% EXP-07A at temperature 0.75.
Both paths reuse the trained ResNet18 encoder. Inference uses a 256 x 256 center crop.

## Checkpoints

Restore these files from the experiment backups, using their paths relative to
the repository root.

| Backup | File | Epoch |
| --- | --- | ---: |
| EXP_04_full_recovery.zip | checkpoints/colorization/COL_EXP_04_frozen_combined_full_recovery/best_model.pt | 1 |
| EXP_07A_backup.zip | checkpoints/colorization_bins/COL_EXP_07A_bins_unweighted/best_delta_e.pt | 18 |

## Run inference

Install the project requirements in your Python environment and run from the
repository root. Use --device cpu on a machine without CUDA.

```shell
python -m src.evaluation.final_colorization infer --image grayscale.png --out colorized.png --device cpu
```

## Run training and evaluation

The regression and color-bin models use the existing training entry points. Use
--help to inspect the checkpoint, run-name, and training options.

```shell
python -m src.training.train_colorization --help
python -m src.training.train_colorization_bins --help
python -m src.evaluation.final_colorization --help
```

Evaluate the frozen ensemble on the 5,794-image official CUB test split.

```shell
python -m src.evaluation.final_colorization test --out exp10_test --device cuda
```

With --ddcolor-repo PATH, the test command also scores DDColor (model
ddcolor_modelscope) as a separate external baseline on the same grayscale
inputs. The DDColor repository and its inference dependencies must be set up
separately. The output directory must be new.

Official EXP-10 test scores were 24.6537 dB PSNR, 0.04459 MAE, 0.93745 SSIM,
and 13.2817 Delta E. Validation experiment scripts are available in the
colorization branch history at commit c623610.
