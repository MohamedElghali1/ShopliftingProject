# Frozen R3D-18 MIL validation

## Current results

The splits were rebuilt so that videos sharing footage stay together. The
current validation results for all three models are in
[error_analysis.md](error_analysis.md):

| Metric | Frozen R3D-18 | Frozen 2D ResNet-18 | Fine-tuned R3D-18 |
| --- | ---: | ---: | ---: |
| F1 | 0.857 | 0.765 | 0.929 |
| ROC-AUC | 0.862 | 0.653 | 0.913 |

The chosen model, fine-tuned R3D-18, scored F1 0.833 on the test set: see
[test_results.md](test_results.md).

## Earlier results on the first splits (do not quote)

> Everything below used splits in which footage was shared between training,
> validation and test. It is kept as a record only.

The first MIL run used 127 training videos and 28 validation videos from the
fixed MNNIT v1 splits. R3D-18 encoded 768 training clips and 170 validation
clips on CPU. It used two-second windows and added a final window if needed
to cover the source's end. The encoder stayed frozen, with one seeded
augmentation draw cached per training clip. Only the linear classifier head
was optimized. This setup used the existing video labels.

## Validation results

| Metric | Value |
| --- | ---: |
| Shoplifting precision | 0.824 (14/17 flagged videos) |
| Shoplifting recall | 1.000 (14/14 positive videos) |
| Shoplifting F1 | 0.903 |
| ROC-AUC | 0.867 |
| Selected threshold | 0.4691 |

The validation confusion matrix contains 11 true negatives, 3 false
positives, 0 false negatives and 14 true positives. The model used seed 42,
eight videos per training batch, AdamW at learning rate 0.001 and weight
decay 0.0001, and patience 8. Epoch 32 had the best validation F1, with
validation loss breaking epoch ties. Training reached epoch 40.

The same validation set selected the checkpoint and threshold, so its
metrics may be optimistic. On this balanced validation split, predicting
Shoplifting for all 28 videos would give F1 of 0.667. A supervised comparison
and the final test run are still pending. This is a small staged dataset, and
actors or settings may recur between splits.

## Timing check

Six positive validation sources were sampled with seed 42 before comparing
model scores. A review of frames about one third of a second apart gave five
candidate event intervals. The item transfer in the sixth source was unclear.
The top-scoring model window had some overlap in four of the five usable
sources. This is an exploratory check of candidate times, with a small sample
and a lenient overlap rule. The
[timing sheet](../splits/mil_validation_timestamps.csv) has separate columns
for confirmed times. Reviewers should confirm these using the original
footage before reporting localization performance.

## Reproduction

Run `python -m src.train` followed by `python -m src.evaluate` in the project
environment. The output directory contains the validation metrics and the
highest-scoring interval for every validation video. Evaluating the selected
checkpoint reproduced the saved validation outputs byte for byte.

The unit tests passed, and a separate CLI smoke run on eight generated
training clips and four generated validation clips reduced training loss from
0.635 to 0.018 across six epochs, including a checkpoint restart after epoch
three. Those clips were used to check the pipeline.

## Phase 5 comparison

On the student-friendly code, the default `python -m src.train` run selected
R3D-18 epoch 32 again. `python -m src.evaluate` reproduced the reported
precision, recall, F1 and ROC-AUC. The threshold matched to four decimal
places, 0.4691.

The 2D baseline uses ImageNet ResNet-18. It averages the features of the same
16 frames before scoring each clip. Both runs used the same 127 training and
28 validation videos, the same windows and training crops, seed 42, max-pooling
MIL, and the same rules for selecting the epoch and threshold. The two encoders
use their own pretrained image statistics and feature caches.

| Validation metric | Frozen R3D-18 | Frozen 2D ResNet-18 |
| --- | ---: | ---: |
| Shoplifting precision | 0.824 (14/17) | 0.786 (11/14) |
| Shoplifting recall | 1.000 (14/14) | 0.786 (11/14) |
| Shoplifting F1 | 0.903 | 0.786 |
| ROC-AUC | 0.867 | 0.781 |
| Selected threshold | 0.4691 | 0.3414 |
| Selected epoch | 32 | 1 |
| Confusion matrix (`[[TN, FP], [FN, TP]]`) | `[[11, 3], [0, 14]]` | `[[11, 3], [3, 11]]` |

R3D-18 caught three more positive videos at the same false-positive count. The
comparison favors R3D-18 on this validation set. Its use of time and its video
pretraining both differ from the 2D baseline, so the measured gap reflects the
full encoder setup. The final test run is pending.

To reproduce the 2D run from the root of the checkout, use the project Python
environment and run the following commands.

```powershell
python -m src.train --model resnet18
python -m src.evaluate --model resnet18
```

The baseline stopped after epoch 9, and evaluating its saved best checkpoint
reproduced the validation metrics. Its outputs are in `data/mil-resnet18/`.

## Stage 2 CPU pilot

I ran one Stage 2 epoch on the real train and validation videos while preparing
the Kaggle run. It started from the Stage 1 head and used the same video
labels. `layer4` trained at 0.0001 and the head at 0.001, with BatchNorm
running statistics held fixed. Validation selected epoch 1 and threshold 0.5705.

```powershell
python -m src.finetune --epochs 1 --output data/mil-r3d18-stage2-cpu
```

| Validation metric | Frozen R3D-18 | Frozen 2D ResNet-18 | Stage 2 CPU, one epoch |
| --- | ---: | ---: | ---: |
| Shoplifting precision | 0.824 | 0.786 | 0.636 (14/22) |
| Shoplifting recall | 1.000 | 0.786 | 1.000 (14/14) |
| Shoplifting F1 | 0.903 | 0.786 | 0.778 |
| ROC-AUC | 0.867 | 0.781 | 0.786 |
| Selected threshold | 0.4691 | 0.3414 | 0.5705 |

The Stage 2 confusion matrix was `[[6, 8], [0, 14]]` on 28 validation videos.
The pilot matched frozen R3D-18's recall and flagged five additional Normal
videos.

## Stage 2 GPU run

The full run used an RTX 5050 laptop GPU, up to 12 epochs, started from a
Stage 1 head rebuilt on the CPU that reproduced the frozen result exactly
(epoch 32, F1 0.903). Validation selected epoch 10 and threshold 0.0193.

```powershell
python -m src.finetune --stage1 data/mil-r3d18/best.pt --epochs 12
```

| Validation metric | Frozen R3D-18 | Stage 2 GPU, epoch 10 |
| --- | ---: | ---: |
| Shoplifting precision | 0.824 (14/17) | 0.867 (13/15) |
| Shoplifting recall | 1.000 (14/14) | 0.929 (13/14) |
| Shoplifting F1 | 0.903 | 0.897 |
| ROC-AUC | 0.867 | 0.888 |
| Selected threshold | 0.4691 | 0.0193 |

The confusion matrix was `[[12, 2], [1, 13]]`. Fine-tuning flagged one fewer
Normal video and missed one Shoplifting video, so F1 did not improve. ROC-AUC
rose slightly, but on 28 videos these differences are too small to call either
model better. Training loss fell from 1.35 to 0.08 while validation loss rose
from 0.64 at epoch 6 to 1.15 at epoch 12, which points to overfitting, and the
very low threshold means the probabilities are poorly calibrated. The final
test run is still pending.
