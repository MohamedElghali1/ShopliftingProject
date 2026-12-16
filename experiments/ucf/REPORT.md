# Our experiments, and why the model with more data was not better

This page is written so that someone new to AI and computer vision can follow it and explain it.

## The short answer

We added UCF-Crime videos to the training data. The new model:

- **got better on UCF videos:** it caught 8 of 10 thefts instead of 4, with the same number of false alarms;
- **got worse at false alarms on our first dataset (MNNIT):** it caught 3 more thefts, but wrongly flagged 5 of 13 normal videos, instead of none.

So it did not fail completely. It traded caution for sensitivity. We keep the old model as the official one.

## 1. How the system works

1. **Cut** each video into 2-second clips.
2. **Look** at 16 frames from each clip, shrunk to a small square of 112 × 112 pixels.
3. **Score** each clip with a network called **R3D-18**. It looks at several frames together, so it can see movement.
4. **Decide:** the video gets the score of its **most suspicious clip**. If that score is above a **threshold**, we flag the video for a person to review.

We only know whether a *whole video* contains theft, not *which seconds*. Learning from such labels is called **Multiple Instance Learning (MIL)**.

Training has two stages. R3D-18 already learned about general human actions from a large video collection (Kinetics-400).

- **Stage 1 (frozen):** keep all of that and train only the final decision layer.
- **Stage 2 (fine-tuning):** also adjust the last block of the network (`layer4`).

## 2. Words the examiner may use

| Word | Plain meaning |
| --- | --- |
| Training set | Videos the model learns from |
| Validation set | Videos used to choose the best version and the threshold |
| Test set | Videos kept aside and used once, for the final honest score |
| Threshold | How suspicious a score must be before we flag it |
| Precision | Of the videos we flagged, how many were really theft |
| Recall | Of the real thefts, how many we caught |
| F1 | One number that combines precision and recall (1 is best) |
| ROC-AUC | How well theft videos are ranked above normal ones, at any threshold (1 is perfect, 0.5 is guessing) |
| Epoch | One pass over all the training videos |
| Overfitting | Memorising the training videos instead of learning the general idea |
| Data leakage | The model is tested on footage it already saw while training |

## 3. All our experiments

Each step below is in [`experiments.csv`](../../experiments.csv).

### Round 1: the first splits (do not quote these scores)

| # | What we tried | Validation F1 | ROC-AUC | What we learned |
| --- | --- | ---: | ---: | --- |
| 1 | R3D-18, Stage 1 | 0.903 | 0.867 | Our starting point |
| 2 | The same run again, to check it repeats | 0.903 | 0.867 | It repeats |
| 3 | 2D ResNet-18 (looks at single pictures) | 0.786 | 0.781 | Worse: movement matters |
| 4 | Stage 2, only 1 epoch on the processor | 0.778 | 0.786 | Worse: more false alarms |
| 5 | Stage 2, full run on the graphics card | 0.897 | 0.888 | No clear change; signs of overfitting |

**The problem we found:** many MNNIT files are overlapping cuts of one recording. 15 of 28 validation videos and 7 of 27 test videos shared footage with training videos. This is **data leakage**, so these scores are not trustworthy.

**The fix:** put all videos that share footage into one group, keep each group in one list, and train everything again.

### Round 2: the corrected splits (these count)

28 validation videos.

| # | What we tried | F1 | ROC-AUC | Did it improve? |
| --- | --- | ---: | ---: | --- |
| 6 | R3D-18, Stage 1 | 0.857 | 0.862 | New starting point |
| 7 | 2D ResNet-18 | 0.765 | 0.653 | No, clearly worse |
| 8 | R3D-18, Stage 2 (fine-tuned) | 0.929 | 0.913 | **Yes, the best.** This is our official model |
| 9 | Official model on the test set, once | 0.833 | 0.879 | Final result: 23 of 27 right, no false alarms, 4 thefts missed |

Be careful with number 8: its best result came from a single epoch (epoch 2), other epochs scored 0.79 to 0.86, and 28 videos are few.

### Round 3: adding UCF-Crime videos

| # | What we tried | F1 | ROC-AUC | Did it improve? |
| --- | --- | ---: | ---: | --- |
| 10 | Stage 1 and Stage 2 on MNNIT + UCF | 0.826 | 0.894 | See below |

That 0.826 was measured on 59 different validation videos, so **do not compare it with rows 6 to 8**. To compare fairly, both models must score the same videos:

**MNNIT test videos (27)**

| | Old model | New model |
| --- | ---: | ---: |
| Thefts caught | 10 of 14 | 13 of 14 |
| False alarms | 0 of 13 | 5 of 13 |
| Videos judged right | 23 | 21 |
| F1 | 0.833 | 0.812 |
| ROC-AUC | 0.879 | 0.879 |

**UCF videos neither model trained on (42)**

| | Old model | New model |
| --- | ---: | ---: |
| Thefts flagged | 4 of 10 | 8 of 10 |
| False alarms | 3 of 32 | 3 of 32 |
| Videos judged right | 33 | 37 |

The test set had already been used once, so these MNNIT numbers are only a report. We did not tune anything with them.

## 4. Why more data did not make it better

"More data" helps when the new data looks like the data you care about. UCF-Crime does not: it is real CCTV, from many places, often long, while MNNIT is short acted clips in one lab.

The first reason below can be checked in the code and split lists. The others are **likely explanations that we have not tested**.

### Reason 1: the training balance changed (checked)

| Training list | Theft videos | Normal videos | Weight on a theft mistake |
| --- | ---: | ---: | ---: |
| Old | 64 | 63 | 0.98 |
| New | 96 | 158 | 1.65 |

We added 32 theft and 95 normal videos. The code then automatically makes a missed theft count more (`positive_weight` in `src/train.py` and `weight` in `src/finetune.py`). So the new model was told: *missing a theft is worse than a false alarm*. That fits what we saw: more thefts caught, more false alarms. We have not measured how much of the change this causes.

### Reason 2: the threshold was chosen on a mixture

The threshold (0.8072) was chosen on MNNIT and UCF validation videos together. It does not have to be the best one for MNNIT alone. Normal MNNIT videos must now score very high, because 5 of them pass even this stricter-looking number. Thresholds of two different models cannot be compared directly.

### Reason 3: we do not know when the theft happens

A UCF theft video can be several minutes long, and the theft only a few seconds. In Stage 2 the model learns from **one clip per video**: the one it already finds most suspicious. If that clip shows someone just walking, the model learns that walking is theft. We saw this sign: in UCF videos 018 and 022, the new model flags people who are only walking or browsing.

### Reason 4: most of the extra footage is barely used

Because of "one clip per video per epoch", a 10-minute video teaches Stage 2 about as much as a 5-second one. However long they are, we added only 127 new training videos.

### Reason 5: the picture is very small

Each frame becomes 112 × 112 pixels, and only the middle square is kept. In wide CCTV views, hands and items are tiny, and action near the sides can be cut off.

## 5. Can we fix it?

There are things worth trying. **None has been tried yet**, so we cannot promise any of them works. The videos and model weights were not on the computer where this report was written.

| Order | Idea | Why | Cost |
| --- | --- | --- | --- |
| 1 | Compare both models on the MNNIT **validation** videos | Shows whether the false alarms appear there too, without touching the test set | No training |
| 2 | Choose the threshold on MNNIT validation only | Addresses reason 2 | No training |
| 3 | Set the theft weight to 1.0 and train again | Addresses reason 1 | One training run |
| 4 | Mark when the theft happens in the 32 UCF theft training videos, and train on those clips | Addresses reason 3, probably the most useful | Hand work and training |
| 5 | Learn from the few most suspicious clips, not only one | Addresses reasons 3 and 4 | Code change and training |
| 6 | Crop around people instead of the middle of the frame | Addresses reason 5 | Larger code change |

Change **one thing at a time**, choose with validation videos only, and do not use the old test set again to choose. A new claim of "better" needs new test videos.

## 6. Limits we should admit

- The numbers of videos are small. One video changes recall by about 0.07 on MNNIT and by 0.10 on the 10 UCF thefts.
- Each setup was trained with one random seed. Another seed could give different numbers.
- Every UCF theft video was treated as its own group. If two come from the same shop, the UCF result may look better than it is. We have not checked.
- For videos over 10 minutes, the training code reads the chosen clip again with a new random crop and flip, so it can differ a little from the clip that was scored.
- A flag does not prove theft, or even that the model looked at the right moment. A person must always check.

## 7. Questions the examiner may ask

**Why did more data not help?**
It was a different kind of data. It helped on videos like itself (4 to 8 thefts caught on UCF) and added false alarms on MNNIT. The balance between theft and normal also changed, and we only have video-level labels.

**So is the new model worse?**
On MNNIT it makes more false alarms, with the same ROC-AUC (0.879). On UCF it is better. For a shop, false alarms can accuse innocent people, so we keep the old model.

**Why is ROC-AUC the same but the results different?**
ROC-AUC measures the ranking of videos. F1 and the counts also depend on where the threshold is.

**What was your biggest lesson?**
Check for data leakage. Our first splits shared footage, so we fixed them and trained everything again.

**What would you do next?**
Compare on validation, fix the class weight, and mark the theft times in the UCF training videos.

**Can this be used in a real shop?**
No. It is a course project on small, mostly staged data.
