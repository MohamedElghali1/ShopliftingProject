# Phase 7: error analysis

This analysis uses validation videos. The chosen model was run on the test set
afterwards, once: see [test_results.md](test_results.md).

## Shared footage, and how it was fixed

Many files in this dataset are overlapping cuts of one longer recording. The
first splits treated each file as its own group, so 15 of 28 validation videos
and 7 of 27 test videos shared footage with training videos. Scores from those
splits are not scores on unseen footage.

`python -m src.check_overlap --write-groups` now puts all files that share
footage into one group: 147 overlapping pairs, 182 videos, 90 groups. The new
splits keep each group together, and `python -m src.check_overlap` reports 0
pairs across a split border. All models were then trained again.

The check finds overlapping frames from the same camera. Two cuts of one
recording that do not overlap, or the same person on another day, are not
detected.

## Results on the new splits (validation)

| Metric | Frozen R3D-18 | Frozen 2D ResNet-18 | Fine-tuned R3D-18 |
| --- | ---: | ---: | ---: |
| Precision | 0.857 | 0.650 | 0.929 |
| Recall | 0.857 | 0.929 | 0.929 |
| F1 | 0.857 | 0.765 | 0.929 |
| ROC-AUC | 0.862 | 0.653 | 0.913 |
| Threshold | 0.5042 | 0.1228 | 0.7021 |
| Best epoch | 24 | 27 | 2 |

Both video models do better than the 2D model. The fine-tuned model is best on
validation, so it is the candidate for the test run. Treat its lead with care:
it comes from epoch 2 alone, while the other epochs scored 0.79 to 0.86, and 28
videos are few. The same videos chose the epoch and the threshold.

## Which videos were wrong

Fine-tuned R3D-18:

| Video | True label | Probability | Deciding window | What happens in it |
| --- | --- | ---: | --- | --- |
| Normal (37) | Normal | 0.807 | 2-4 s | A person handles items on the table. |
| Shoplifting (30) | Shoplifting | 0.029 | 6-8 s | A person stands at the table; the model sees nothing unusual. |

The frozen model flagged Normal (33) and Normal (43), and missed
Shoplifting (30) and Shoplifting (39).

![Probability of every validation video](figures/val_scores.png)

![Confusion matrix](figures/val_confusion.png)

The threshold is fragile. It equals the score of one Shoplifting video, and
three Normal videos score between 0.63 and 0.69, just under it.

## Grad-CAM

```powershell
python -m src.gradcam "data/Dataset/Normal/Normal (37).mp4" --checkpoint data/mil-r3d18-stage2/best.pt
```

The pictures are saved in `data/figures/` by default, which is not committed
because the frames show people. What we saw on the fine-tuned model:

- Shoplifting (37), correct: the heat is on the bag and the hands.
- Normal (37), a false alarm: the heat is also on the hands and the items.
- Shoplifting (30), a miss: the map is almost empty, so no area pushed the score
  toward shoplifting.

The model seems to react to hands working with items, in correct and wrong
cases alike. Three pictures cannot prove that. Grad-CAM shows where a score came
from, not whether the reason is sensible, and `layer4` has only 2 time steps.

## Demo

```powershell
python -m src.demo "data/Dataset/Shoplifting/Shoplifting (37).mp4" --checkpoint data/mil-r3d18-stage2/best.pt
```

It writes a marked video, a plot of the score over time and a CSV to
`data/demo/`. `REVIEW` means a person should look at the clip. It never means
that someone stole.

The default windows are 2 s long and start every 1 s. The threshold was chosen
with windows that do not overlap. With 1 s steps the fine-tuned model also
flags Normal (43) on validation (0.709). Pass `--stride 2` for flags that match
the validation table.

## Limits

- The footage is staged in one lab, with a small number of people and rooms.
- People and scenes still recur across splits.
- False alarms accuse innocent people if a flag is treated as proof.
