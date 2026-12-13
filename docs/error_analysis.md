# Phase 7: error analysis

The test set has not been scored by any model.

## Read this first: footage is shared between splits

Many files in this dataset are overlapping cuts of one longer recording. The
splits treat each file as its own group, so parts of the same recording are in
train, validation and test. Run the check yourself:

```powershell
python -m src.check_overlap
```

| Videos | Share footage with | Count |
| --- | --- | ---: |
| Validation | training | 15 of 28 |
| Test | training | 7 of 27 |
| Test | validation | 3 of 27 |

The check reports a pair when at least half of the sampled frames match at one
time shift, or when the files are byte-for-byte identical (for example
`Normal (52)` in train and `Normal (44)` in test). Shorter overlaps are not
counted, so these numbers are lower limits.

**This means the validation scores in this project are not scores on unseen
footage, and a test run on the current splits would not be either.** The fix is
to put all files that share footage into one group, make new splits and train
again. That changes the frozen splits, so the team has to agree first.

On the 13 validation videos with no detected overlap with training, the frozen
model caught 9 of 9 Shoplifting videos and flagged 2 of 4 Normal videos. That is
too few to estimate performance.

## Which videos were wrong

Frozen R3D-18 (Stage 1), threshold 0.4691:

| Video | True label | Probability | Deciding window | What happens in it |
| --- | --- | ---: | --- | --- |
| Normal (20) | Normal | 0.479 | 4-6 s | A person stands at the table. Barely over the threshold. |
| Normal (69) | Normal | 0.987 | 8-10 s | A person handles a backpack next to the goods. |
| Normal (89) | Normal | 0.776 | 6-8 s | A person handles items on the table. |

It missed no Shoplifting video. The fine-tuned model (Stage 2) flagged
Normal (69) and Normal (89), and missed Shoplifting (59). That video shares
footage with Normal (48), which is in training with the label Normal.

![Probability of every validation video](figures/val_scores.png)

![Confusion matrix](figures/val_confusion.png)

Several correct Shoplifting videos score just above the threshold, so a small
change of threshold would change the results.

## Grad-CAM

```powershell
python -m src.gradcam "data/Dataset/Normal/Normal (69).mp4"
```

The pictures are saved in `data/figures/`, which is not committed because the
frames show people. What we saw on the frozen model:

- Normal (69), a false alarm: the heat is on the backpack and the hands.
- Shoplifting (14), correct: the heat is also on the item held at the body.
- Shoplifting (42), correct: the heat is on the person's body and hands.
- Normal (89), a false alarm: a broad area around the hands and the table.
- Normal (20), a false alarm: the heat starts on the floor and lower body, which
  does not look like a meaningful clue.

A possible explanation for Normal (69) is that the model reacts to handling a
bag. Five pictures cannot prove that. Grad-CAM shows where the score came from,
not whether the reason is sensible, and `layer4` has only 2 time steps, so it
says little about when something happened.

## Demo

```powershell
python -m src.demo "data/Dataset/Shoplifting/Shoplifting (14).mp4"
```

It writes a marked video, a plot of the score over time and a CSV to
`data/demo/`. `REVIEW` means a person should look at the clip. It never means
that someone stole.

The default windows are 2 s long and start every 1 s. The threshold was chosen
with windows that do not overlap. On the 28 validation videos both settings gave
the same flags, but more windows can raise the highest score on other videos.

## Limits

- The footage is staged in one lab, with a small number of people and rooms.
- Shared footage between splits, described above.
- False alarms accuse innocent people if a flag is treated as proof.
