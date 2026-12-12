# Frozen R3D-18 MIL validation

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
