# Group annotations and dataset splits

Many files in dataset v1 are overlapping cuts of one recording. All files that
share footage, directly or through a chain, have the same `group` in
`groups.csv`, and a group is never divided between splits. The group name is the
lowercase path of its first video. There are 182 videos in 90 groups.

People, scenes and recording sessions may still recur across splits, so these
splits measure performance on footage the model has not seen, within this
dataset only.

| Split | Normal | Shoplifting | Total | Groups |
| --- | ---: | ---: | ---: | ---: |
| Train | 63 | 64 | 127 | 40 |
| Validation | 14 | 14 | 28 | 25 |
| Test | 13 | 14 | 27 | 25 |

Use the committed manifests for dataset v1. To rebuild them, move the old
`train.csv`, `val.csv` and `test.csv` away, then run from the repository root:

```powershell
python -m src.check_overlap --write-groups
python -m src.make_splits
python -m src.check_overlap
```

The first command compares every pair of videos and rewrites `groups.csv`. The
second writes `train.csv`, `val.csv` and `test.csv` with columns
`path,label,group`. The third checks that no footage crosses a split border.
Paths are relative to `data/`. Label `0` is Normal and label `1` is
Shoplifting. The target is 70/15/15 with both classes in each split.

`mil_validation_timestamps.csv` was written for the first validation split, so
most of its videos are no longer in validation. None of its times are filled in.
