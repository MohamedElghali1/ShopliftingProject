# Model comparison

Four models, each scored on two lists of videos that it did not train on:

- **MNNIT test** (`splits/test.csv`): 27 videos, 14 with shoplifting.
- **UCF-Crime held-out** (`experiments/ucf/splits/ucf_test.csv`): 42 videos, 10 with shoplifting.

A video gets the score of its highest two-second window and is flagged when that score
reaches the model's saved threshold. No threshold was changed for this comparison.

## MNNIT test

| Model | Thefts caught | False alarms | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2D ResNet-18 | 12 of 14 | 8 of 13 | 0.600 | 0.857 | 0.706 | 0.681 |
| R3D-18 frozen | 9 of 14 | 5 of 13 | 0.643 | 0.643 | 0.643 | 0.736 |
| **R3D-18 fine-tuned (official)** | 10 of 14 | 0 of 13 | 1.000 | 0.714 | **0.833** | **0.879** |
| R3D-18 fine-tuned on MNNIT + UCF | 13 of 14 | 5 of 13 | 0.722 | 0.929 | 0.812 | **0.879** |

## UCF-Crime held-out

| Model | Thefts caught | False alarms | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2D ResNet-18 | 7 of 10 | 12 of 32 | 0.368 | 0.700 | 0.483 | 0.697 |
| R3D-18 frozen | 7 of 10 | 7 of 32 | 0.500 | 0.700 | 0.583 | 0.806 |
| R3D-18 fine-tuned (official) | 4 of 10 | 3 of 32 | 0.571 | 0.400 | 0.471 | 0.875 |
| **R3D-18 fine-tuned on MNNIT + UCF** | 8 of 10 | 3 of 32 | 0.727 | 0.800 | **0.762** | **0.963** |

## Reading the tables

- On MNNIT the official model has the best F1 and is the only one with no false alarms.
- On UCF-Crime the model that also trained on UCF-Crime videos is clearly the best.
- The first three models never saw UCF-Crime videos in training.

## Limits

- The lists are small: one video changes recall by 0.07 on MNNIT and 0.10 on UCF-Crime.
- The MNNIT test list had already been used for the [final test](test_results.md). These
  numbers are a report only: do not use them to choose or tune a model.
- A flagged video does not show that the model looked at the moment of the theft.
  See the [UCF report](../experiments/ucf/REPORT.md).
