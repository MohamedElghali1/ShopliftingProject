# Session summary (13-14 December 2026)

## What was done

1. Simplified the code for students and explained every line in `CODE_GUIDE.md`.
2. Merged the 2D ResNet-18 baseline (Phase 5).
3. Added layer4 fine-tuning (Phase 6) and trained it on an RTX 5050 laptop.
4. Added error analysis, Grad-CAM and a sliding-window demo (Phase 7).
5. Found that many videos are overlapping cuts of one recording, so the first
   splits leaked footage. Grouped them, rebuilt the splits and retrained.
6. Ran the test set once (Phase 8).

All of it is merged into `main`.

## Results on the corrected splits

| Model | Validation F1 | Test F1 |
| --- | ---: | ---: |
| Frozen 2D ResNet-18 | 0.765 | not run |
| Frozen R3D-18 | 0.857 | not run |
| Fine-tuned R3D-18 (chosen) | 0.929 | 0.833 |

On test: precision 1.000, recall 0.714, ROC-AUC 0.879, 23 of 27 videos right.

## Things to remember

- Scores from the first splits (for example 0.903) should not be quoted.
- The test set is used up. Do not tune anything on it.
- The footage is staged in one lab, and people and scenes recur across splits.
- No other dataset has been tested yet.
- Trained models are only in `data/` on this laptop. Do not delete it.
- The fine-tuned model is `data/mil-r3d18-stage2/best.pt`.
