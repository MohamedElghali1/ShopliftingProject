# Group annotations and dataset splits

> **Known problem:** these splits group by file, but many files are overlapping
> cuts of one recording. Run `python -m src.check_overlap`. See
> [the error analysis](../docs/error_analysis.md).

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

Use the committed manifests for dataset v1. `src/make_splits.py` reads
`groups.csv` and writes the three split files. To run it again, first move the
old `train.csv`, `val.csv` and `test.csv` away, then run the following from the
repository root with the project environment active.

```powershell
python -m src.make_splits
```

The command writes `train.csv`, `val.csv`, and `test.csv` with columns
`path,label,group`. Paths are relative to `data/`. Label `0` is Normal and label
`1` is Shoplifting. The target is 70/15/15 with both classes in each split. The
command refuses to overwrite existing split files.
