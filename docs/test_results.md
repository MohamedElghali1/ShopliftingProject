# Phase 8: final test result

The test set was run once, on 2026-12-14, with the model and threshold chosen
on validation: fine-tuned R3D-18 (Stage 2, epoch 2), threshold 0.7020. Nothing
was tuned after seeing these numbers, and nothing should be.

| Metric | Validation (28 videos) | Test (27 videos) |
| --- | ---: | ---: |
| Shoplifting precision | 0.929 (13/14) | **1.000 (10/10)** |
| Shoplifting recall | 0.929 (13/14) | **0.714 (10/14)** |
| Shoplifting F1 | 0.929 | **0.833** |
| ROC-AUC | 0.913 | **0.879** |

Test confusion matrix (rows are the true label, columns the prediction):

| | Predicted Normal | Predicted Shoplifting |
| --- | ---: | ---: |
| Normal (13) | 13 | 0 |
| Shoplifting (14) | 4 | 10 |

23 of 27 videos were classified correctly.

## Missed videos

| Video | Probability | Deciding window |
| --- | ---: | --- |
| Shoplifting (2) | 0.116 | 8-10 s |
| Shoplifting (70) | 0.285 | 8.9-10.9 s |
| Shoplifting (77) | 0.444 | 8-10 s |
| Shoplifting (40) | 0.622 | 4-6 s |

## What it means

- No Normal video was flagged, but 4 of 14 thefts were missed. The threshold
  chosen on validation is strict.
- The score is lower than on validation, as expected: validation chose the
  epoch and the threshold.
- 27 videos are few. One video changes recall by about 0.07.
- The footage is staged in one lab, and people and scenes recur across splits.
  These numbers say nothing about a real shop or another camera.
- Only the chosen model was run on the test set, so there is no test
  comparison between the three models.

## Reproduce

Follow the [README](../README.md): extract the dataset, run `src.train`, then
`src.finetune`, then:

```powershell
python -m src.final_run --checkpoint data/mil-r3d18-stage2/best.pt --split test
```

The command refuses to run again while `final-test` exists next to the model.
GPU training is not bit-for-bit repeatable, so a retrained model can differ a
little. These runs used an RTX 5050 laptop GPU with PyTorch 2.11.0 (CUDA 12.8).
