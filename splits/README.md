# Group annotations and dataset splits

Open `groups.csv` and fill in the `group` column for every video. Keep the
provided `path` and `label` columns. Watch the footage and use an anonymous ID
such as `group-001`. Give videos the same ID when they share an actor, scene,
or recording session that could leak information across splits. When a video
connects two groups, use one ID for the combined group. Use the same IDs across
both classes and leave uncertain rows blank until the team can review them.

From the repository root with the project environment active, run the following
once the group assignments are complete.

```powershell
python -m src.make_splits --data-root data --splits-dir splits
```

The command writes `train.csv`, `val.csv`, and `test.csv` with columns
`path,label,group`. Paths are relative to `data/`. Label `0` is Normal and label
`1` is Shoplifting. Group IDs are trimmed and matched without regard to case.
The target is 70/15/15 with both classes in each split. Actual proportions
depend on group sizes. Review and commit the three manifests together. The
command refuses to overwrite them on a rerun.

Run `python -m src.make_splits --data-root data --splits-dir splits --init` to
create the blank annotation template in a fresh splits directory. The command
preserves an existing annotation sheet.
