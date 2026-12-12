# Code guide

## Pipeline

```mermaid
flowchart LR
    A[Dataset videos] --> B[Inspect videos in src/inspect_data.py]
    B --> S[Assign group-based splits in src/make_splits.py]
    S --> C[Decode and preprocess 16 frames in src/data.py]
    C --> D[Score the clip with R3D-18 in src/model.py]
    D --> M[Pool the clip scores per video in src/mil.py]
    M --> E[Train and save a checkpoint in src/train.py]
    M --> F[Measure video performance in src/evaluate.py]
```

The first training path uses video-level MIL with a frozen R3D-18 encoder.

## Repository files

| File or directory | Purpose and use |
| --- | --- |
| `requirements.txt` | Uses package names such as `pandas` and `pytest` so everyone can install the project dependencies with the commands in the README. |
| `src/inspect_data.py` | Run `python -m src.inspect_data --data-root data` in the project environment to print the class counts, durations, recording formats and flagged paths. |
| `src/make_splits.py` | Creates three split manifests from group assignments in a fresh output directory and prints their sizes and class counts. The dataset v1 manifests are already in `splits/`. |
| `src/data.py` | Reads one split and returns normalized clip tensors shaped `(3, 16, 112, 112)` with binary labels. |
| `src/model.py` | Import `build_model` to construct R3D-18 with a trainable classification head. The example below prints the head. |
| `src/mil.py` | Caches R3D-18 clip features and pools their scores per video. |
| `src/train.py` | Run `python -m src.train` to train and validate the MIL head and save its best and latest checkpoints. |
| `src/evaluate.py` | Run `python -m src.evaluate` to score validation videos with the saved head and threshold. |
| `splits/README.md` | Describes the CSV format `path,label,group`. Each group belongs to one split. |
| `splits/groups.csv` | Lists one row per source video and uses that video's relative path as its group ID. |
| `splits/train.csv`, `splits/val.csv`, `splits/test.csv` | Assign the 182 source videos to fixed train, validation, and test splits. |
| `splits/positive_windows.csv` | Records reviewed time intervals for positive clips. Each row has a source path, start time and end time in seconds. |
| `tests/test_data.py` | Run `python -m pytest tests/test_data.py` to check decoded RGB colors, tensor shape, clip windows and shared augmentation. |
| `tests/test_mil.py` | Run `python -m pytest tests/test_mil.py` to verify score pooling, metrics, a tiny overfit and split boundaries. |
| `splits/mil_validation_timestamps.csv` | Records candidate event times for six validation videos and leaves columns for human confirmation. |
| `tests/test_make_splits.py` | Run `python -m pytest tests/test_make_splits.py` to check split boundaries, annotation validation, and overwrite protection. |
| `experiments.csv` | Records the model, settings, validation F1 and notes for each training run. It currently contains the header. |
| `notebooks/` | Will hold the Kaggle training notebook. |
| `README.md` | Gives the environment setup, dataset source and repository rules. |
| `docs/MASTER_PROMPT.md` | Defines the technical specification and the review gate for each phase. |
| `docs/data_report.md` | Records the inventory results and the observations that affect clip sampling and grouping. |
| `docs/plan.md` | Lists the weekly work for the three team members. |
| `.gitignore` | Keeps local items such as videos, weights and `.venv/` out of Git. |

## `src/inspect_data.py`

- `VideoInfo` stores a path relative to the data root, a class name, the decoded
  frame count, first-frame resolution as `(width, height)`, the reported frame
  rate, and any inspection issues. The resolution and frame rate start empty
  because an unreadable file may provide neither.
- `inspect_video(data_root, path, label)` opens one video and returns a
  `VideoInfo`. OpenCV returns each decoded color frame as an array shaped
  `(height, width, 3)`. The inspector reads to the end and compares the number
  of decoded frames with the container's declared count. Opening a file or
  reading its first frame alone could miss errors later in the video. The
  `finally` block releases the file even when inspection stops early.
- `print_summary(videos)` prints counts and estimates duration by dividing the
  decoded frame count by the reported frame rate. It uses videos without flags
  for duration statistics so a partial decode does not appear to be a short
  recording. For example, the v1 run printed `Video files: 182`.
- `find_labeled_videos(data_root)` returns paths paired with class names. A
  video must be inside exactly one recognized class folder so ambiguous paths
  stop the scan with a message. The split script uses the same inventory rules.
- `main()` reads the data root from the command line, calls the finder and
  inspector, and passes the measured records to `print_summary`.

## `src/make_splits.py`

- `Video` is an immutable record with a path, binary label, and group ID. It
  contains metadata only. OpenCV frames and tensors are unnecessary for splitting.
- `read_groups(path, inventory)` reads the group CSV and checks every path
  and label against the inventory. It requires exactly one annotation per video
  and a filled group ID so duplicates, omissions, and blanks cannot affect splits.
- `assign_groups(videos, seed)` returns a list of videos for each split. It
  keeps every group together and starts each split with a mixed-class group or
  a pair of groups that supply both classes. It tries several seeded starting
  assignments and then places larger groups first, choosing the placement
  that increases the size error the least. The best assignment is reproducible
  with the same inputs and seed. Large groups can limit how close it gets to
  the target proportions.
- `split_error(counts, totals, ratio)` computes the squared difference between
  each class's assigned share and its target share. Equal weight per class
  makes the search consider the distribution of both labels.
- `write_csvs(directory, files)` writes the annotation sheet or split manifests.
  It opens each file in exclusive creation mode so a rerun preserves existing
  files, and removes outputs from its own attempt if a write fails.
- `main()` parses the CLI settings and builds the inventory. `--init` writes one
  blank group entry per video. The default command verifies the annotations,
  assigns groups, writes the manifests and prints the count per class.

The split tests write synthetic manifests and check both class coverage and the
absence of shared file paths or group IDs. They also check that blank annotations,
insufficient groups and existing manifests fail without replacing saved splits.

## `src/data.py`

- `Clip` stores the video path, first frame, frame after the last frame, and
  binary label. The end is exclusive, so frames `60` through `119` are stored
  as `[60, 120)`.
- `read_positive_windows(path)` reads the review sheet and returns a list of
  `(start, end)` time pairs per path. It checks that entered times are finite,
  ordered, and unique. Blank template rows are skipped so the dataset can
  report the positive sources that still need review.
- `video_metadata(path)` returns `(fps, frame_count)`. It validates both
  values before the dataset converts seconds to frame indices, then releases
  the OpenCV reader.
- `read_rgb_clip(clip)` selects 16 evenly spaced frame indices between the
  clip's first and last frames. It seeks to the start, decodes in order, and
  repeats frames when an interval has fewer than 16. It resizes selected
  frames to height 128 and width 171 and converts OpenCV's BGR to RGB.
  It returns a `uint8` array shaped `(16, 128, 171, 3)`.
- `preprocess_clip(frames, training)` chooses the crop once and applies it to
  every frame. During training it can also flip the entire clip horizontally.
  Using the same transform throughout preserves the motion between frames.
  During validation and test it always center-crops. It moves channels to the
  front, divides pixel values by 255 and applies the R3D-18 channel means and
  standard deviations. The result is a `float32` tensor shaped
  `(3, 16, 112, 112)`.
- `VideoClipDataset.__init__` reads source paths from one fixed split. For
  Normal sources, it indexes consecutive two-second windows and skips a
  shorter trailing remainder. A source shorter than two seconds supplies
  one window. For Shoplifting sources, it requires at least one reviewed
  interval per source and converts its times to frame indices. Every interval
  inherits the source video's split. The loader indexes intervals first and
  opens the video again only when a clip is requested.
  With `video_labels_only=True`, it covers either class with consecutive
  windows and adds an overlapping final window if needed to cover the tail.
  The returned label is the source label in this mode. MIL applies the label
  to the pooled video score.
- `VideoClipDataset.__len__` returns the number of indexed clips.
  `VideoClipDataset.__getitem__` decodes one indexed clip, applies the
  preprocessing, and returns `(clip_tensor, label)`. A PyTorch `DataLoader`
  stacks the tensors into `(batch, 3, 16, 112, 112)`.

After filling the training sources' positive windows, run this example from
the repository root with the project environment active.

```python
from pathlib import Path
from src.data import VideoClipDataset

dataset = VideoClipDataset(
    Path("data"),
    Path("splits/train.csv"),
    Path("splits/positive_windows.csv"),
    training=True,
)
clip, label = dataset[0]
print(tuple(clip.shape), label)
```

The first training source is Normal, so this prints `(3, 16, 112, 112) 0`.
Pass `training=False` for deterministic validation and test preprocessing.

## `src/model.py`

`build_model(num_classes=2)` takes the number of output classes and returns a
PyTorch model. When you call that model with a tensor shaped
`(batch, 3, 16, 112, 112)`, it returns raw scores shaped `(batch, num_classes)`.
With the default two classes, score positions 0 and 1 correspond to normal and
shoplifting. Softmax can convert those scores to probabilities when presenting
predictions.

1. `r3d_18(weights=R3D_18_Weights.KINETICS400_V1)` loads a video model trained on
   Kinetics-400. This is transfer learning. The small course dataset can build on
   features learned from a larger action-recognition dataset.
2. Setting `requires_grad = False` for the original parameters prevents them
   from receiving gradients. This keeps the pretrained weights fixed during
   head-only training. Frozen BatchNorm layers also need evaluation mode during
   training to preserve their running means and variances.
3. `nn.Linear(model.fc.in_features, num_classes)` replaces the original classifier
   with a new, trainable head. It maps each clip's feature vector to the requested
   number of class scores. Freezing before constructing the new head leaves its
   parameters trainable.

From the repository root after setup, run the following. The first call needs
internet access if the weights are absent from the PyTorch cache.

```powershell
.\.venv\Scripts\python.exe -c "from src.model import build_model; print(build_model().fc)"
```

Expected output from the default classifier is
`Linear(in_features=512, out_features=2, bias=True)`.

## `src/mil.py`

- `VideoBag` holds one source path and label, a `(clips, 512)` feature matrix,
  and the time interval corresponding to each feature row.
- `load_bags(...)` runs the R3D-18 encoder with an identity classification
  layer. The encoder stays in evaluation mode, so BatchNorm statistics stay
  fixed. Training clips receive one seeded random crop and possible flip per
  cached feature. Validation uses a center crop. The cache key incorporates
  the input manifest, file metadata, and encoding settings. A matching cache
  avoids decoding and encoding the same clips again.
- `clip_scores(head, features)` subtracts the Normal logit from the
  Shoplifting logit for each clip. This is the binary log-odds score. Applying
  a sigmoid gives the same Shoplifting probability as a two-class softmax.
- `bag_scores(head, bags)` computes clip scores and takes the maximum within
  each video. It returns a vector shaped `(videos,)`. Every video contributes
  one term to the loss. A positive video can receive a high score from a
  single clip, while a negative video incurs a penalty if any clip scores high.
- `save_checkpoint(path, contents)` writes a temporary file beside the target
  and replaces the target after the write succeeds. A failed write therefore
  preserves the previous checkpoint.

## `src/train.py` and `src/evaluate.py`

- `check_split_boundaries(train_csv, val_csv)` checks that the two manifests
  have disjoint paths and groups before any encoding starts.
- `train_epoch(...)` shuffles the video bags with the epoch seed, batches the
  bags, and computes binary cross-entropy on their pooled logits. It weights
  the positive loss by the negative-to-positive video count ratio and uses
  AdamW to update the linear head. It returns mean loss per video.
- `fit_head(...)` selects a threshold and checkpoint on validation F1. It
  breaks an epoch tie with lower validation loss and stops after the patience
  limit. `latest.pt` stores the head, optimizer, epoch, and run settings so
  resumption can continue with the same data and shuffle sequence. Training
  `main()` parses the settings, loads features and starts this loop.
- `Prediction` holds the video probability, true label, and the time range
  of its highest-scoring window. `predict_videos(head, bags)` calculates one
  such record per video and returns the records in source order.
- `choose_threshold(predictions)` finds the threshold with the highest
  validation F1, breaking ties toward 0.5. `video_metrics(predictions,
  threshold)` computes positive-class precision, recall and F1, ROC-AUC,
  sample counts, and a confusion matrix with Normal first.
- `write_validation(output, predictions, metrics)` saves a JSON metrics file
  and a CSV with one row per video. Evaluation `main()` loads the best head
  and threshold and regenerates the validation outputs without retuning.

## Concepts for review

- A 3D convolution in the R3D-18 backbone spans time, height and width. A
  residual block adds a shortcut to the transformed features, giving gradients
  a direct path through the network.
- Cross-entropy will measure how well the raw class scores match the labels.
  AdamW will use the gradients to update trainable parameters. The learning rate
  controls the size of those updates. Validation F1 will help catch overfitting,
  when the model learns patterns specific to training clips.
- A source video can produce very similar clips. Keeping its group in one split
  prevents data leakage that would inflate the score on held-out clips.
- Shoplifting precision is the fraction of flagged examples that are positive.
  Recall is the fraction of positive examples that were flagged. F1 is their
  harmonic mean. A confusion matrix counts each actual and predicted class
  combination. ROC-AUC measures how well scores rank positives above negatives
  across thresholds.
- Grad-CAM will use gradients at `layer4` to visualize regions that influence a
  prediction. That layer has two temporal positions for a 16-frame input, so
  its heat map gives a coarse view of when the model found evidence.

## Common errors

- If imports fail, run `pip check` with `.venv\Scripts\python.exe` and install
  the dependencies with the same interpreter.
- If `build_model()` fails during the weights download, check internet access.
  Once downloaded, PyTorch can reuse the cached weights.
- If videos are missing in later phases, check that the archive was extracted
  under `data/` and that CSV paths are relative to the data root.
- If the inspector flags a frame count mismatch, check the source video. The
  container might report an inaccurate frame count, or decoding might have
  stopped early.
- If the loader reports missing positive windows, review the named source and
  enter its start and end times in `splits/positive_windows.csv`. If a window
  falls outside the video, check both times against the playback duration.

## Questions an examiner might ask

**Why compare R3D-18 with a 2D baseline?** The baseline averages predictions
made on individual frames. Comparing them on the same frames and splits helps
measure whether motion improves recognition.

**Why does freezing parameters leave BatchNorm statistics at risk?** The
running mean and variance are buffers. BatchNorm updates those buffers in
training mode independently of gradient computation.

**What can this project say about real stores?** The data is small and staged
in a university lab. The model flags clips for human review. Any evaluation of
real use would need to address false accusations, bias and privacy.
