# Experiment: training with UCF-Crime videos

This branch records a second model. **The project's official model is still the one on `main`.**

[REPORT.md](REPORT.md) explains the result in plain words, with all our experiments.

## What changed

The same two training stages were run on the MNNIT videos plus 50 UCF-Crime shoplifting videos
and 150 UCF-Crime normal videos (Hugging Face `mteb/ucf-crime`). No file under `src/` changed.

| List | Videos | Shoplifting |
| --- | ---: | ---: |
| `splits/train.csv` | 254 | 96 |
| `splits/val.csv` | 59 | 22 |
| `splits/ucf_test.csv` (held out) | 42 | 10 |

Stage 2 kept epoch 7 of 12. Validation: F1 0.826, ROC-AUC 0.894, threshold 0.8072.

## Old and new model on the same videos

MNNIT test (27 videos). The test set had already been used once, so this is a report only and
nothing was tuned on it.

| | Old (`main`) | New |
| --- | ---: | ---: |
| Thefts caught | 10 of 14 | 13 of 14 |
| False alarms | 0 of 13 | 5 of 13 |
| Judged right | 23 of 27 | 21 of 27 |
| F1 | 0.833 | 0.812 |
| ROC-AUC | 0.879 | 0.879 |

Held-out UCF videos (42):

| | Old | New |
| --- | ---: | ---: |
| Thefts flagged | 4 of 10 | 8 of 10 |
| False alarms, shop scenes | 0 of 10 | 2 of 10 |
| False alarms, other scenes | 3 of 22 | 1 of 22 |

## Limits

- The new model is not better on the first dataset.
- In UCF Shoplifting 018 and 022 it flags people who are only walking or browsing, so a flagged
  video does not show that the theft was found.
- The model keeps only the middle square of each frame, so action near the sides can be cut off.
- Ten held-out thefts is a small sample.

## Run it again

Run from the repository root. Videos and model weights are not in git.

1. `python experiments/ucf/download_ucf.py` downloads both sets into `data/` (about 7.4 GB)
2. `python experiments/ucf/make_ucf_splits.py` writes `data/ucf-run/splits/`
3. `python experiments/ucf/train_ucf.py` trains into `data/ucf-run/`; run it again to resume
4. `python experiments/ucf/score.py` scores the held-out videos with both models

On the training laptop the new weights are `data/ucf-run/stage2/best.pt` and the old ones are
`data/mil-r3d18-stage2/best.pt`.

These scripts are explained in [`docs/CODE_GUIDE.md`](../../docs/CODE_GUIDE.md), sections 4.31 to 4.34.
