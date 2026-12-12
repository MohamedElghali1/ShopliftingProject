# Phase 1 data report

The [MNNIT Shoplifting Dataset v1](https://data.mendeley.com/datasets/r3yjf35hzr/1)
is by Mohd. Aquib Ansari and Dushyant Kumar Singh and is licensed under CC BY 4.0.
The local `Dataset.zip` measured 760,562,047 bytes and matched the SHA-256 in
[`MASTER_PROMPT.md`](MASTER_PROMPT.md). It extracted into `data/Dataset/Normal/`
and `data/Dataset/Shoplifting/`.

## Measured results

| Class | MP4 files | Shortest (s) | Median (s) | Longest (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal | 90 | 5.23 | 11.20 | 20.67 | 1,015.63 |
| Shoplifting | 92 | 7.03 | 10.87 | 13.47 | 1,007.77 |

All 182 files decoded to their declared frame count. OpenCV flagged **0** files
for decoding or metadata issues. The first decoded frame was 640 × 480 in 174
videos and 1920 × 1080 in eight videos. All files reported 30 fps. Duration was
estimated as the decoded frame count divided by the reported frame rate.

To reproduce the inventory after extracting the archive, run this command from
the repository root with the project environment active.

```powershell
python -m src.inspect_data --data-root data
```

## Decisions for later phases

The filenames contain the class and a sequence number. The team confirmed
that each source video represents a distinct incident and chose its relative
path as the group ID. This supports evaluation on held-out incidents within the
dataset. Actors, scenes and recording sessions could recur across splits.

Positive source videos run from 7.03 to 13.47 seconds. Ask reviewers to mark
when the theft is visible before labeling shorter windows from these videos.
Keep all windows from the same source video in the same split and retain the
group constraints across source videos.
