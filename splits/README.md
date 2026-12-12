# Group annotations and dataset splits

For dataset v1, each source video is a separate incident. The `group` column
in `groups.csv` uses the lowercase relative path of that source video. All clips
sampled from one source inherit its split. Actors, scenes and recording sessions
may recur across splits, so these manifests measure performance on held-out
incidents within the dataset.

| Split | Normal | Shoplifting | Total |
| --- | ---: | ---: | ---: |
| Train | 63 | 64 | 127 |
| Validation | 14 | 14 | 28 |
| Test | 13 | 14 | 27 |

Use the committed manifests for dataset v1. When generating manifests in a
fresh output directory, place `groups.csv` there and run the following from the
repository root with the project environment active.

```powershell
python -m src.make_splits --data-root data --splits-dir path/to/output
```

The command writes `train.csv`, `val.csv`, and `test.csv` with columns
`path,label,group`. Paths are relative to `data/`. Label `0` is Normal and label
`1` is Shoplifting. Group IDs are trimmed and matched without regard to case.
The target is 70/15/15 with both classes in each split. The command refuses to
overwrite existing manifests.

Add `--init` to create a blank annotation template in a fresh splits directory.
The command preserves an existing sheet.
