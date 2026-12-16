# Code guide: every line explained

The project uses video scores to flag clips from a staged dataset for review. This guide explains every non-blank line of code, including the notebooks. It covers the frozen R3D-18 run, the frozen 2D baseline, Stage 2 fine-tuning, and the UCF-Crime experiment.

## 1. The big picture

```mermaid
flowchart LR
    V[Videos] --> D[data.py: 2 s windows, 16 frames each]
    D --> M[model.py: frozen R3D-18 or 2D ResNet-18]
    M --> P[mil.py: encode and score clips, keep the highest per video]
    P --> T[train.py: learn the last layer]
    P --> E[evaluate.py: metrics]
    T --> R[finetune.py: start from the Stage 1 head]
    D --> R
    R --> E
    S[make_splits.py: train / val / test lists] --> D
```

`inspect_data.py` is a one-off check of the raw videos.

## 2. How to run it

Set up the environment as described in the [README](../README.md), then, from the project folder:

| Command | What it does |
| --- | --- |
| `python -m pytest` | runs the tests (no dataset needed) |
| `python -m src.inspect_data --data-root data` | prints a report on the videos |
| `python -m src.errors` | lists validation mistakes and draws charts |
| `python -m src.gradcam <video>` | saves a heat-map picture |
| `python -m src.demo <video>` | scores a video over time and marks a copy |
| `python -m src.check_overlap` | finds footage shared between splits |
| `python -m src.check_overlap --write-groups` | regroups the videos before `make_splits` |
| `python -m src.final_run --checkpoint <best.pt> --split test` | the one-time test run |
| `python -m src.train` | builds features, then trains (the first run is the slow one) |
| `python -m src.evaluate` | scores the validation videos with the saved model |
| `python -m src.train --model resnet18` | encodes clips with 2D ResNet-18 and trains the same MIL head |
| `python -m src.evaluate --model resnet18` | scores the validation videos with the saved 2D baseline |
| `python -m src.finetune` | trains R3D-18 `layer4` and its head on video labels |
| `python experiments/ucf/download_ucf.py` | downloads the UCF-Crime videos (about 7.4 GB) |
| `python experiments/ucf/make_ucf_splits.py` | writes the experiment's video lists |
| `python experiments/ucf/train_ucf.py` | trains the experiment's model |
| `python experiments/ucf/score.py` | compares the old and new models on held-out UCF videos |
| `python -m src.finetune --resume --epochs 16` | resumes Stage 2 from the last completed epoch |

The [notebooks](../notebooks/) run the same code step by step. Open them in Jupyter or VS Code and run the cells from top to bottom; section 4 explains each one. Line numbers there restart in every cell.

`train` prints one line per epoch (`epoch 01  train_loss=…  val_loss=…  val_f1=…  threshold=…`) followed by the metrics. Each model writes `best.pt`, `validation_metrics.json`, `validation_windows.csv` and two feature files to its own folder, `data/mil-r3d18/` or `data/mil-resnet18/`.

`finetune` also writes `latest.pt` with the optimizer and scaler state needed to resume. The default Stage 2 directory is `data/mil-r3d18-stage2/`. The Kaggle notebook uses `/kaggle/working/stage2` so its checkpoints can be saved as outputs.

## 3. Python you need to read this code

| You see | It means |
| --- | --- |
| `import x` / `from x import y` | use code written elsewhere |
| `def name(a, b=2):` | a function; `b` is 2 if not given |
| `"""text"""` | a docstring: a description, not executed |
| `# text` | a comment |
| `f"total {n}"` | text with the value of `n` inserted |
| `[x * 2 for x in items]` | build a list with a loop, in one line |
| `{k: v for ...}` / `{a for ...}` | the same for a dictionary / a set |
| `with open(...) as file:` | use a file and close it automatically |
| `items[2:5]` | positions 2, 3 and 4 |
| `@something` | a decorator: adds behaviour to what follows |

Words used below: a **tensor** is a multi-dimensional array of numbers; its **shape** lists the size of each dimension.

## 4. The code, line by line

### 4.1 `src/inspect_data.py`

Phase 1. Reads every video from start to end, then prints how many there are, how long they are, their formats, and which ones are broken. Nothing is changed or saved.

#### Imports

Tools this file borrows from Python and OpenCV.

```python
"""Count the videos and check that every frame can be read."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import cv2
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Count the videos and check that every frame can be read."""` | A *docstring*: a description of the file. Python stores it in the variable `__doc__`. |
| 3 | `import argparse` | `argparse` reads options typed after the command, such as `--data-root`. |
| 4 | `from collections import Counter` | `Counter` counts how many times each value appears. |
| 5 | `from pathlib import Path` | `Path` represents a file or folder path and works on Windows and Linux. |
| 6 | `from statistics import median` | `median` returns the middle value of a list. |
| 8 | `import cv2` | `cv2` is OpenCV, the library that opens videos and reads frames. |

#### Reading one video

Opens one file, reads all of its frames and returns what it found.

```python
def inspect_video(path):
    """Read a whole video and return its label, size, frame rate and length."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    size = None
    frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        size = (frame.shape[1], frame.shape[0])  # (width, height)
        frames += 1
    capture.release()

    return {
        "path": path,
        "label": path.parent.name,  # the folder is the label: Normal or Shoplifting
        "size": size,
        "fps": fps,
        "seconds": frames / fps if fps > 0 else 0,
        "broken": frames == 0 or fps <= 0 or frames != declared_frames,
    }
```

| Line | Code | What it does |
| ---: | --- | --- |
| 11 | `def inspect_video(path):` | Defines a function that takes one video's path. |
| 12 | `"""Read a whole video and return its label, size, frame rate and length."""` | Docstring saying what the function gives back. |
| 13 | `capture = cv2.VideoCapture(str(path))` | Opens the video. OpenCV wants the path as a string, hence `str(path)`. |
| 14 | `fps = capture.get(cv2.CAP_PROP_FPS)` | Asks the file for its frame rate (frames per second). |
| 15 | `declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))` | Asks how many frames the file *says* it has. `int` turns the decimal answer into a whole number. |
| 16 | `size = None` | The frame size is unknown until a frame has been read. |
| 17 | `frames = 0` | Counter for the frames we really manage to read. |
| 18 | `while True:` | Loop forever; the `break` below is the way out. |
| 19 | `ok, frame = capture.read()` | Reads the next frame. `ok` is `False` when there is nothing left; `frame` is the picture. |
| 20 | `if not ok:` | If reading failed... |
| 21 | `break` | ...leave the loop. |
| 22 | `size = (frame.shape[1], frame.shape[0])  # (width, height)` | A frame is an array shaped `(height, width, 3)`, so `shape[1]` is the width and `shape[0]` the height. |
| 23 | `frames += 1` | Count this frame. |
| 24 | `capture.release()` | Closes the video file. |
| 26 | `return {` | Starts building a dictionary (name → value) to hand back. |
| 27 | `"path": path,` | The file's path, so a broken file can be named later. |
| 28 | `"label": path.parent.name,  # the folder is the label: Normal or Shoplifting` | The class is the name of the folder that holds the video: `Normal` or `Shoplifting`. |
| 29 | `"size": size,` | Width and height in pixels. |
| 30 | `"fps": fps,` | Frame rate. |
| 31 | `"seconds": frames / fps if fps > 0 else 0,` | Length in seconds = frames ÷ frames per second. The `if` avoids dividing by zero. |
| 32 | `"broken": frames == 0 or fps <= 0 or frames != declared_frames,` | `True` if nothing could be read, the frame rate is missing, or the real frame count differs from the declared one. |
| 33 | `}` | Ends the dictionary. |

#### Printing the summary

Turns the list of dictionaries into a readable report.

```python
def print_summary(videos):
    """Print counts, durations, video formats and any broken files."""
    print(f"Video files: {len(videos)}")
    for label in ("Normal", "Shoplifting"):
        durations = [v["seconds"] for v in videos if v["label"] == label and not v["broken"]]
        print(f"{label}: {sum(v['label'] == label for v in videos)}")
        if durations:
            print(
                f"  seconds: min {min(durations):.2f}, median {median(durations):.2f}, "
                f"max {max(durations):.2f}, total {sum(durations):.2f}"
            )

    print("Formats (width x height, fps): number of videos")
    for (size, fps), count in Counter((v["size"], v["fps"]) for v in videos).most_common():
        print(f"  {size} at {fps:g}: {count}")

    broken = [v["path"] for v in videos if v["broken"]]
    print(f"Broken files: {len(broken)}")
    for path in broken:
        print(f"  {path}")
```

| Line | Code | What it does |
| ---: | --- | --- |
| 36 | `def print_summary(videos):` | Takes the list made by `inspect_video`. |
| 37 | `"""Print counts, durations, video formats and any broken files."""` | Docstring. |
| 38 | `print(f"Video files: {len(videos)}")` | `len` is the number of items. The `f` before the quotes lets `{...}` insert values into the text. |
| 39 | `for label in ("Normal", "Shoplifting"):` | Repeat the block once for each class. |
| 40 | `durations = [v["seconds"] for v in videos if v["label"] == label and not v["broken"]]` | A *list comprehension*: builds a list of the lengths of this class's videos, skipping broken ones. |
| 41 | `print(f"{label}: {sum(v['label'] == label for v in videos)}")` | Prints how many videos have this label. `sum` of `True`/`False` values counts the `True` ones. |
| 42 | `if durations:` | Only continue if the list is not empty (`min` of an empty list is an error). |
| 43 | `print(` | Starts a `print` that is split over several lines. |
| 44 | `f"  seconds: min {min(durations):.2f}, median {median(durations):.2f}, "` | Shortest and typical length. `:.2f` shows 2 decimals. |
| 45 | `f"max {max(durations):.2f}, total {sum(durations):.2f}"` | Longest and total length. Two strings placed next to each other are joined. |
| 46 | `)` | Ends the `print`. |
| 48 | `print("Formats (width x height, fps): number of videos")` | Header line for the list of formats. |
| 49 | `for (size, fps), count in Counter((v["size"], v["fps"]) for v in videos).most_common():` | Counts how many videos share each `(size, fps)` pair, most common first, and loops over them. |
| 50 | `print(f"  {size} at {fps:g}: {count}")` | Prints one format. `:g` shows `30.0` as `30`. |
| 52 | `broken = [v["path"] for v in videos if v["broken"]]` | Collects the paths of the broken videos. |
| 53 | `print(f"Broken files: {len(broken)}")` | Prints how many there are. |
| 54 | `for path in broken:` | For each broken one... |
| 55 | `print(f"  {path}")` | ...print its path. |

#### Running it from the command line

`python -m src.inspect_data --data-root data`

```python
def main():
    """Find the .mp4 files under the data folder and summarize them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    paths = sorted(args.data_root.rglob("*.mp4"))
    if not paths:
        parser.error(f"no videos found in {args.data_root}; extract Dataset.zip first")
    print_summary([inspect_video(path) for path in paths])


if __name__ == "__main__":
    main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 58 | `def main():` | The function that runs when you start this file. |
| 59 | `"""Find the .mp4 files under the data folder and summarize them."""` | Docstring. |
| 60 | `parser = argparse.ArgumentParser(description=__doc__)` | Creates the option reader, using the file's docstring as the `--help` text. |
| 61 | `parser.add_argument("--data-root", type=Path, default=Path("data"))` | Adds the `--data-root` option: a path, `data` if not given. |
| 62 | `args = parser.parse_args()` | Reads what was typed. The value is now in `args.data_root`. |
| 64 | `paths = sorted(args.data_root.rglob("*.mp4"))` | `rglob` searches the folder and all its sub-folders for `.mp4` files. `sorted` gives a fixed order. |
| 65 | `if not paths:` | If nothing was found... |
| 66 | `parser.error(f"no videos found in {args.data_root}; extract Dataset.zip first")` | ...print the message and stop the program. |
| 67 | `print_summary([inspect_video(path) for path in paths])` | Inspects every video and passes the results to the printer. |
| 70 | `if __name__ == "__main__":` | `__name__` equals `"__main__"` only when the file is *run*, not when another file imports it. |
| 71 | `main()` | Start the program. |

### 4.2 `src/make_splits.py`

Phase 2. Divides the 182 videos into **train** (the model learns from these), **validation** (used to choose settings) and **test** (used once, at the very end). A *group* is a set of videos that must never be separated; here every video is its own group. The split files are already saved, so you do not need to run this.

```python
"""Divide the videos into train, validation and test, keeping each group together."""

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from .data import read_split

COLUMNS = ("path", "label", "group")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
ATTEMPTS = 64


def split_error(counts, totals, ratio):
    """How far a split is from its target share of each class (0 is perfect)."""
    return sum((counts[label] / total - ratio) ** 2 for label, total in totals.items())


def assign_groups(videos, seed):
    """Return {"train": rows, "val": rows, "test": rows} with no group in two splits."""
    groups = defaultdict(list)
    for video in videos:
        groups[video["group"]].append(video)
    # A group can hold several videos, sometimes of both classes.
    group_counts = {name: Counter(v["label"] for v in rows) for name, rows in groups.items()}
    totals = Counter(v["label"] for v in videos)
    names = sorted(groups)

    rng = random.Random(seed)
    best_error = float("inf")
    for _ in range(ATTEMPTS):
        # Biggest groups first; groups of the same size come in a random order.
        rng.shuffle(names)
        order = sorted(names, key=lambda name: len(groups[name]), reverse=True)
        assignment = {split: [] for split in RATIOS}
        counts = {split: Counter() for split in RATIOS}
        for name in order:

            def cost(split):
                after = split_error(counts[split] + group_counts[name], totals, RATIOS[split])
                return after - split_error(counts[split], totals, RATIOS[split])

            chosen = min(RATIOS, key=cost)  # the split that needs this group most
            assignment[chosen].append(name)
            counts[chosen] += group_counts[name]

        error = sum(split_error(counts[s], totals, RATIOS[s]) for s in RATIOS)
        both_classes = all(counts[s][label] for s in RATIOS for label in totals)
        if both_classes and error < best_error:
            best_error, best = error, assignment

    return {
        split: sorted(
            (video for name in names for video in groups[name]), key=lambda v: v["path"]
        )
        for split, names in best.items()
    }


def write_splits(folder, splits):
    """Write one CSV per split. Mode "x" refuses to overwrite a saved split."""
    for name, videos in splits.items():
        with open(folder / f"{name}.csv", "x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(videos)


def main():
    """Read splits/groups.csv and write train.csv, val.csv and test.csv."""
    splits = assign_groups(read_split("splits/groups.csv"), seed=42)
    write_splits(Path("splits"), splits)
    for name, videos in splits.items():
        theft = sum(v["label"] == "1" for v in videos)
        print(f"{name}: {len(videos)} videos ({theft} shoplifting)")


if __name__ == "__main__":
    main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Divide the videos into train, validation and test, keeping each group together."""` | Docstring for the file. |
| 3 | `import csv` | `csv` reads and writes comma-separated files. |
| 4 | `import random` | `random` provides shuffling. |
| 5 | `from collections import Counter, defaultdict` | `Counter` counts values. `defaultdict(list)` is a dictionary that creates an empty list the first time a key is used. |
| 6 | `from pathlib import Path` | `Path` for file paths. |
| 8 | `from .data import read_split` | Borrows the CSV reader from `data.py`. The dot means "from this same folder". |
| 10 | `COLUMNS = ("path", "label", "group")` | The three columns of every split file. |
| 11 | `RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}` | Target share of each split: 70 %, 15 %, 15 %. |
| 12 | `ATTEMPTS = 64` | How many random divisions to try before keeping the best. |
| 15 | `def split_error(counts, totals, ratio):` | `counts` = videos of each class in this split, `totals` = videos of each class overall, `ratio` = the target share. |
| 16 | `"""How far a split is from its target share of each class (0 is perfect)."""` | Docstring. |
| 17 | `return sum((counts[label] / total - ratio) ** 2 for label, total in totals.items())` | For each class: (the split's share − target share), squared, then added up. Squaring makes big misses count more and removes the minus sign. Doing it per class keeps both classes balanced. |
| 20 | `def assign_groups(videos, seed):` | Takes the list of videos (one dictionary each) and a `seed` that fixes the randomness. |
| 21 | `"""Return {"train": rows, "val": rows, "test": rows} with no group in two splits."""` | Docstring describing the result. |
| 22 | `groups = defaultdict(list)` | Will map each group name to its videos. |
| 23 | `for video in videos:` | For every video... |
| 24 | `groups[video["group"]].append(video)` | ...add it to its group's list. |
| 25 | `# A group can hold several videos, sometimes of both classes.` | Comment: videos that share footage are one group, whatever their labels. |
| 26 | `group_counts = {name: Counter(v["label"] for v in rows) for name, rows in groups.items()}` | For each group, count its videos per label. Labels are the text `"0"` or `"1"` because CSV values are text. |
| 27 | `totals = Counter(v["label"] for v in videos)` | Counts the videos per label in the whole dataset. |
| 28 | `names = sorted(groups)` | Every group name in a fixed starting order. |
| 30 | `rng = random.Random(seed)` | A random generator with a fixed seed: it produces the same "random" order every run. |
| 31 | `best_error = float("inf")` | "Infinity", so the first attempt is always better. |
| 32 | `for _ in range(ATTEMPTS):` | `_` is a name for a loop value we never use. |
| 33 | `# Biggest groups first; groups of the same size come in a random order.` | Comment describing the next two lines. |
| 34 | `rng.shuffle(names)` | Mix the order. |
| 35 | `order = sorted(names, key=lambda name: len(groups[name]), reverse=True)` | Largest groups first. Sorting keeps the shuffled order among equal sizes. |
| 36 | `assignment = {split: [] for split in RATIOS}` | Start with three empty splits. |
| 37 | `counts = {split: Counter() for split in RATIOS}` | Start every class count at 0. |
| 38 | `for name in order:` | Place one group at a time. |
| 40 | `def cost(split):` | A small function, inside the loop, that says how bad it would be to give this group to `split`. |
| 41 | `after = split_error(counts[split] + group_counts[name], totals, RATIOS[split])` | The split's error *after* adding the group. |
| 42 | `return after - split_error(counts[split], totals, RATIOS[split])` | Minus its error *before*. A negative result means adding it helps. |
| 44 | `chosen = min(RATIOS, key=cost)  # the split that needs this group most` | Choose the split whose error improves most. |
| 45 | `assignment[chosen].append(name)` | Adds the group to that split. |
| 46 | `counts[chosen] += group_counts[name]` | Updates that split's counts. |
| 48 | `error = sum(split_error(counts[s], totals, RATIOS[s]) for s in RATIOS)` | Total error of this whole attempt. |
| 49 | `both_classes = all(counts[s][label] for s in RATIOS for label in totals)` | Does every split have at least one video of each class? |
| 50 | `if both_classes and error < best_error:` | Keep this attempt if it is valid and the closest so far to 70/15/15. |
| 51 | `best_error, best = error, assignment` | ...remember its error and its assignment. |
| 53 | `return {` | Builds the final dictionary. |
| 54 | `split: sorted(` | For each split, a sorted list... |
| 55 | `(video for name in names for video in groups[name]), key=lambda v: v["path"]` | ...of all the videos of all its groups, ordered by path. |
| 56 | `)` | Ends `sorted(`. |
| 57 | `for split, names in best.items()` | Loops over the best attempt. |
| 58 | `}` | Ends the dictionary. |
| 61 | `def write_splits(folder, splits):` | Takes an output folder and the result of `assign_groups`. |
| 62 | `"""Write one CSV per split. Mode "x" refuses to overwrite a saved split."""` | Docstring. |
| 63 | `for name, videos in splits.items():` | For each split name and its videos... |
| 64 | `with open(folder / f"{name}.csv", "x", newline="", encoding="utf-8") as file:` | ...create `train.csv`, `val.csv` or `test.csv`. Mode `"x"` raises an error if the file already exists. `with` closes the file automatically. |
| 65 | `writer = csv.DictWriter(file, fieldnames=COLUMNS)` | A writer that turns dictionaries into CSV rows. |
| 66 | `writer.writeheader()` | Writes the line `path,label,group`. |
| 67 | `writer.writerows(videos)` | Writes all the videos. |
| 70 | `def main():` | Runs when the file is started. |
| 71 | `"""Read splits/groups.csv and write train.csv, val.csv and test.csv."""` | Docstring. |
| 72 | `splits = assign_groups(read_split("splits/groups.csv"), seed=42)` | Reads all videos from `groups.csv` and divides them. Seed 42 reproduces the committed files. |
| 73 | `write_splits(Path("splits"), splits)` | Saves the three files. |
| 74 | `for name, videos in splits.items():` | For each split... |
| 75 | `theft = sum(v["label"] == "1" for v in videos)` | ...count its Shoplifting videos... |
| 76 | `print(f"{name}: {len(videos)} videos ({theft} shoplifting)")` | ...and print a one-line summary. |
| 79 | `if __name__ == "__main__":` | True only when the file is run directly. |
| 80 | `main()` | Start. |

### 4.3 `src/data.py`

Phase 3. A video is too big to give to the model in one piece, so it is cut into **windows** of 2 seconds. From each window we take 16 frames and turn them into a block of numbers (a *tensor*) of shape `(3, 16, 112, 112)`: 3 colours, 16 frames, 112 × 112 pixels.

#### Imports and settings

```python
"""Cut videos into short windows and turn each window into an R3D-18 input."""

import csv

import cv2
import numpy as np
import torch

CLIP_SECONDS = 2.0
NUM_FRAMES = 16
RESIZE_HEIGHT = 128
RESIZE_WIDTH = 171
CROP_SIZE = 112
R3D_MEAN = (0.43216, 0.394666, 0.37645)
R3D_STD = (0.22803, 0.22145, 0.216989)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Cut videos into short windows and turn each window into an R3D-18 input."""` | Docstring for the file. |
| 3 | `import csv` | `csv` reads the split files. |
| 5 | `import cv2` | OpenCV, for reading videos. |
| 6 | `import numpy as np` | `numpy` (short name `np`) works with arrays of numbers. |
| 7 | `import torch` | `torch` is PyTorch, the deep-learning library. |
| 9 | `CLIP_SECONDS = 2.0` | Each window is 2 seconds long. |
| 10 | `NUM_FRAMES = 16` | The model expects 16 frames per clip. |
| 11 | `RESIZE_HEIGHT = 128` | Frames are first resized to this height... |
| 12 | `RESIZE_WIDTH = 171` | ...and this width. |
| 13 | `CROP_SIZE = 112` | Then a 112 × 112 square is cut out. |
| 14 | `R3D_MEAN = (0.43216, 0.394666, 0.37645)` | Average red, green and blue values of the data R3D-18 was trained on. |
| 15 | `R3D_STD = (0.22803, 0.22145, 0.216989)` | Their standard deviations. Both must be copied exactly, or the model sees "strange colours". |
| 16 | `IMAGENET_MEAN = (0.485, 0.456, 0.406)` | Mean red, green and blue values used by the pretrained ImageNet model. |
| 17 | `IMAGENET_STD = (0.229, 0.224, 0.225)` | The matching ImageNet standard deviations for the three channels. |

#### read_split

Used by several files to load a split.

```python
def read_split(split_csv):
    """Return the rows of a split file. Each row has a path, a label and a group."""
    with open(split_csv, newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))
```

| Line | Code | What it does |
| ---: | --- | --- |
| 20 | `def read_split(split_csv):` | Takes the path of a CSV file. |
| 21 | `"""Return the rows of a split file. Each row has a path, a label and a group."""` | Docstring. |
| 22 | `with open(split_csv, newline="", encoding="utf-8-sig") as file:` | Opens the file. `newline=""` is what the `csv` module asks for; `utf-8-sig` ignores the invisible marker Excel adds at the start. |
| 23 | `return list(csv.DictReader(file))` | Returns a list of dictionaries such as `{"path": ..., "label": "0", "group": ...}`. |

#### clip_windows

Decides where each window starts and ends. A window `(start, end)` includes frame `start` and stops just before `end`.

```python
def clip_windows(video_path):
    """Return the video's frame rate and its list of (start_frame, end_frame) windows."""
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if fps <= 0 or frame_count <= 0:
        raise ValueError(f"could not read video: {video_path}")

    length = min(round(CLIP_SECONDS * fps), frame_count)
    starts = list(range(0, frame_count - length + 1, length))
    if starts[-1] + length < frame_count:
        starts.append(frame_count - length)  # one more window so the ending is not lost
    return fps, [(start, start + length) for start in starts]
```

| Line | Code | What it does |
| ---: | --- | --- |
| 26 | `def clip_windows(video_path):` | Takes one video's path. |
| 27 | `"""Return the video's frame rate and its list of (start_frame, end_frame) windows."""` | Docstring. |
| 28 | `capture = cv2.VideoCapture(str(video_path))` | Opens the video. |
| 29 | `fps = capture.get(cv2.CAP_PROP_FPS)` | Frames per second (30 in this dataset). |
| 30 | `frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))` | Total number of frames. |
| 31 | `capture.release()` | Closes the video. |
| 32 | `if fps <= 0 or frame_count <= 0:` | If either value is zero or less, the file could not be read... |
| 33 | `raise ValueError(f"could not read video: {video_path}")` | ...so stop with a message. Without this, later lines would fail in a confusing way. |
| 35 | `length = min(round(CLIP_SECONDS * fps), frame_count)` | Window length in frames (2 × 30 = 60). `min` handles videos shorter than 2 seconds. |
| 36 | `starts = list(range(0, frame_count - length + 1, length))` | Start frames 0, 60, 120, ... as far as a full window still fits. |
| 37 | `if starts[-1] + length < frame_count:` | If the last window stops before the end of the video... |
| 38 | `starts.append(frame_count - length)  # one more window so the ending is not lost` | ...add one more window that ends exactly at the last frame. It overlaps the previous one. Without it, a theft in the last second could be missed. |
| 39 | `return fps, [(start, start + length) for start in starts]` | Returns the frame rate and the list of `(start, end)` pairs. |

#### read_frames

Loads 16 frames of one window.

```python
def read_frames(video_path, start, end):
    """Read 16 evenly spaced frames from [start, end) as RGB, shape (16, 128, 171, 3)."""
    indices = np.linspace(start, end - 1, NUM_FRAMES).round().astype(int)
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)

    frames = []
    current = start - 1
    for index in indices:
        while current < index:
            ok, frame = capture.read()
            current += 1
            if not ok:
                capture.release()
                raise ValueError(f"could not read frame {current} of {video_path}")
        resized = cv2.resize(frame, (RESIZE_WIDTH, RESIZE_HEIGHT))
        frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))

    capture.release()
    return np.stack(frames)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 42 | `def read_frames(video_path, start, end):` | Takes the video path and the window. |
| 43 | `"""Read 16 evenly spaced frames from [start, end) as RGB, shape (16, 128, 171, 3)."""` | Docstring giving the output shape: 16 frames, 128 high, 171 wide, 3 colours. |
| 44 | `indices = np.linspace(start, end - 1, NUM_FRAMES).round().astype(int)` | 16 evenly spaced frame numbers from the first to the last frame of the window, rounded to whole numbers. In a window shorter than 16 frames some numbers repeat. |
| 45 | `capture = cv2.VideoCapture(str(video_path))` | Opens the video. |
| 46 | `capture.set(cv2.CAP_PROP_POS_FRAMES, start)` | Jumps to the window's first frame. |
| 48 | `frames = []` | The frames we collect. |
| 49 | `current = start - 1` | Number of the last frame read so far (none yet, so one before the start). |
| 50 | `for index in indices:` | For each frame number we want... |
| 51 | `while current < index:` | ...keep reading until we reach it. If the number repeats, this loop does nothing and the same frame is used again. |
| 52 | `ok, frame = capture.read()` | Read one frame. |
| 53 | `current += 1` | Remember which one it was. |
| 54 | `if not ok:` | If reading failed... |
| 55 | `capture.release()` | ...close the file... |
| 56 | `raise ValueError(f"could not read frame {current} of {video_path}")` | ...and stop with a message. |
| 57 | `resized = cv2.resize(frame, (RESIZE_WIDTH, RESIZE_HEIGHT))` | Shrink the frame to 171 × 128. Note that OpenCV wants `(width, height)`. |
| 58 | `frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))` | OpenCV stores colours as Blue-Green-Red. The model was trained on Red-Green-Blue, so swap them, then keep the frame. |
| 60 | `capture.release()` | Close the video. |
| 61 | `return np.stack(frames)` | Stack the 16 frames into one array `(16, 128, 171, 3)`. |

#### preprocess_clip

Turns raw pixels into what the model expects.

```python
def preprocess_clip(frames, training=False, model_name="r3d18"):
    """Crop, maybe flip, and normalize a clip. Returns shape (3, 16, 112, 112)."""
    max_top = RESIZE_HEIGHT - CROP_SIZE
    max_left = RESIZE_WIDTH - CROP_SIZE
    if training:
        top = torch.randint(max_top + 1, ()).item()
        left = torch.randint(max_left + 1, ()).item()
    else:
        top = max_top // 2
        left = max_left // 2
    frames = frames[:, top:top + CROP_SIZE, left:left + CROP_SIZE]
    if training and torch.rand(()).item() < 0.5:
        frames = frames[:, :, ::-1]  # mirror left to right

    clip = torch.from_numpy(frames.copy()).permute(3, 0, 1, 2).float() / 255
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if model_name == "resnet18" else (R3D_MEAN, R3D_STD)
    mean = torch.tensor(mean).view(3, 1, 1, 1)
    std = torch.tensor(std).view(3, 1, 1, 1)
    return (clip - mean) / std
```

| Line | Code | What it does |
| ---: | --- | --- |
| 64 | `def preprocess_clip(frames, training=False, model_name="r3d18"):` | `training=True` enables augmentation. `model_name` chooses the normalization. |
| 65 | `"""Crop, maybe flip, and normalize a clip. Returns shape (3, 16, 112, 112)."""` | Docstring giving the output shape. |
| 66 | `max_top = RESIZE_HEIGHT - CROP_SIZE` | Spare pixels vertically: 128 − 112 = 16. |
| 67 | `max_left = RESIZE_WIDTH - CROP_SIZE` | Spare pixels horizontally: 171 − 112 = 59. |
| 68 | `if training:` | During training... |
| 69 | `top = torch.randint(max_top + 1, ()).item()` | ...pick a random top edge from 0 to 16. `.item()` turns a one-number tensor into a plain number. |
| 70 | `left = torch.randint(max_left + 1, ()).item()` | ...and a random left edge from 0 to 59. |
| 71 | `else:` | Otherwise (validation and test)... |
| 72 | `top = max_top // 2` | ...use the middle, so results are the same every time. |
| 73 | `left = max_left // 2` | Same for left. |
| 74 | `frames = frames[:, top:top + CROP_SIZE, left:left + CROP_SIZE]` | Cut out the square. The first `:` keeps all 16 frames, so **every frame is cropped the same way**. |
| 75 | `if training and torch.rand(()).item() < 0.5:` | During training, with 50 % probability... |
| 76 | `frames = frames[:, :, ::-1]  # mirror left to right` | ...reverse the width axis, mirroring the whole clip. |
| 78 | `clip = torch.from_numpy(frames.copy()).permute(3, 0, 1, 2).float() / 255` | `.copy()` makes a normal array (a mirrored view cannot go into PyTorch). `permute` reorders `(frames, height, width, colour)` to `(colour, frames, height, width)`. `.float() / 255` changes pixel values from 0–255 to 0–1. |
| 79 | `mean, std = (IMAGENET_MEAN, IMAGENET_STD) if model_name == "resnet18" else (R3D_MEAN, R3D_STD)` | Use ImageNet statistics for ResNet-18 and Kinetics statistics for R3D-18. |
| 80 | `mean = torch.tensor(mean).view(3, 1, 1, 1)` | Give the means shape `(3, 1, 1, 1)` so each applies to a whole color channel. |
| 81 | `std = torch.tensor(std).view(3, 1, 1, 1)` | Give the standard deviations the same shape. |
| 82 | `return (clip - mean) / std` | *Normalization*: subtract the mean, divide by the standard deviation. |

#### video_clips

Both training stages use this to load a whole video in short windows.

```python
def video_clips(path, training=False, model_name="r3d18"):
    """Load one video's clip tensors and their time windows in seconds."""
    fps, windows = clip_windows(path)
    clips = torch.stack([preprocess_clip(read_frames(path, start, end), training, model_name)
                         for start, end in windows])
    return clips, [(start / fps, end / fps) for start, end in windows]
```

| Line | Code | What it does |
| ---: | --- | --- |
| 85 | `def video_clips(path, training=False, model_name="r3d18"):` | Take one file, an augmentation switch and an encoder name. |
| 86 | `"""Load one video's clip tensors and their time windows in seconds."""` | Docstring describing the two returned values. |
| 87 | `fps, windows = clip_windows(path)` | Get the frame rate and the bounds of each clip in frames. |
| 88 | `clips = torch.stack([preprocess_clip(read_frames(path, start, end), training, model_name)` | Decode and preprocess a clip, then combine the clip tensors with `stack`. |
| 89 | `for start, end in windows])` | Repeat for every window in this video. |
| 90 | `return clips, [(start / fps, end / fps) for start, end in windows]` | Return `(clips, 3, 16, 112, 112)` and convert the frame bounds to seconds. |

### 4.4 `src/model.py`

**R3D-18** uses filters across height, width and time. Its Kinetics-400 weights were trained on videos. **ResNet-18** uses filters across height and width, and its ImageNet weights were trained on images. Each model makes 512 features for the last layer. The MIL code computes one feature row per clip.

#### The whole file

```python
"""Pretrained R3D-18 and ResNet-18 with a new 2-class head."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.video import R3D_18_Weights, r3d_18


def build_model(model_name="r3d18"):
    """Load pretrained weights, freeze the encoder, and add a new head."""
    if model_name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    else:
        model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)  # new layers are trainable
    return model


def load_trained_model(checkpoint, device):
    """Load a trained R3D-18 (Stage 1 or Stage 2) and its chosen threshold."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model()
    model.fc.load_state_dict(state["head"])
    if "layer4" in state:  # only Stage 2 checkpoints changed layer4
        model.layer4.load_state_dict(state["layer4"])
    return model.to(device).eval(), state["threshold"]
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Pretrained R3D-18 and ResNet-18 with a new 2-class head."""` | Docstring naming the two models and their two-class head. |
| 3 | `import torch` | PyTorch, used here to open checkpoint files. |
| 4 | `from torch import nn` | `nn` contains neural network building blocks. |
| 5 | `from torchvision.models import ResNet18_Weights, resnet18` | Import the 2D ResNet-18 and its pretrained weight names. |
| 6 | `from torchvision.models.video import R3D_18_Weights, r3d_18` | The R3D-18 network and the names of its pretrained weights. |
| 9 | `def build_model(model_name="r3d18"):` | Build the requested model. The default is R3D-18. |
| 10 | `"""Load pretrained weights, freeze the encoder, and add a new head."""` | Docstring describing the three steps. |
| 11 | `if model_name == "resnet18":` | Choose the frame-by-frame model for the 2D baseline. |
| 12 | `model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)` | Load ResNet-18 pretrained on ImageNet images. |
| 13 | `else:` | The other model is the video encoder. |
| 14 | `model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)` | Load R3D-18 pretrained on Kinetics-400 videos. |
| 15 | `for parameter in model.parameters():` | A *parameter* is a number the network has learned. Loop over all of them. |
| 16 | `parameter.requires_grad = False` | **Freezing**: no gradient is computed, so this number will not change. |
| 17 | `model.fc = nn.Linear(model.fc.in_features, 2)  # new layers are trainable` | Replace the pretrained classifier with a new one that gives two scores, Normal and Shoplifting. Both encoders supply 512 inputs. |
| 18 | `return model` | Returns the model. |
| 21 | `def load_trained_model(checkpoint, device):` | Build a model from a saved checkpoint. |
| 22 | `"""Load a trained R3D-18 (Stage 1 or Stage 2) and its chosen threshold."""` | Docstring. |
| 23 | `state = torch.load(checkpoint, map_location="cpu", weights_only=True)` | Read the saved weights safely onto the CPU. |
| 24 | `model = build_model()` | Start from the pretrained, frozen R3D-18. |
| 25 | `model.fc.load_state_dict(state["head"])` | Put back the trained last layer. |
| 26 | `if "layer4" in state:  # only Stage 2 checkpoints changed layer4` | Is this a fine-tuned checkpoint? |
| 27 | `model.layer4.load_state_dict(state["layer4"])` | Put back the fine-tuned `layer4`. |
| 28 | `return model.to(device).eval(), state["threshold"]` | Return the model ready for scoring, and its threshold. |

### 4.5 `src/mil.py`

**Multiple Instance Learning (MIL).** We know that a video contains shoplifting, but not *when*. So a video is treated as a *bag* of clips: the bag has the label, and the video's score is the score of its most suspicious clip.

Both encoders are frozen. With the same inputs, each returns the same 512 numbers (*features*) per clip. We save those numbers and train only the small last layer. The 2D model averages the frame features before scoring a clip.

#### Imports and settings

```python
"""Multiple Instance Learning: a video is a "bag" of clips with a single label."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .data import read_split, video_clips
from .model import build_model

CLIPS_PER_BATCH = 4
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Multiple Instance Learning: a video is a "bag" of clips with a single label."""` | Docstring. |
| 3 | `from dataclasses import dataclass` | `dataclass` writes the boring parts of a class for us. |
| 4 | `from pathlib import Path` | `Path` for file paths. |
| 6 | `import torch` | PyTorch. |
| 7 | `from torch import nn` | Neural network layers. |
| 9 | `from .data import read_split, video_clips` | Import the shared CSV reader and clip loader. |
| 10 | `from .model import build_model` | The network from `model.py`. |
| 12 | `CLIPS_PER_BATCH = 4` | Send 4 clips at a time through R3D-18, to save memory. |

#### VideoBag

One video, ready for training.

```python
@dataclass
class VideoBag:
    """One video: its label, one feature row per clip, and each clip's time window."""

    path: str
    label: int
    features: torch.Tensor
    windows: list
```

| Line | Code | What it does |
| ---: | --- | --- |
| 15 | `@dataclass` | A *decorator*: it gives the class below an automatic constructor, `VideoBag(path, label, features, windows)`. |
| 16 | `class VideoBag:` | The class name. |
| 17 | `"""One video: its label, one feature row per clip, and each clip's time window."""` | Docstring. |
| 19 | `path: str` | The video's path from the split file. |
| 20 | `label: int` | 0 = normal, 1 = shoplifting. |
| 21 | `features: torch.Tensor` | A table `(number of clips, 512)`: one row of features per clip. |
| 22 | `windows: list` | The `(start, end)` time in seconds of each clip, in the same order as the rows. |

#### encode_batch

R3D-18 encodes a clip in one pass. ResNet-18 encodes the same frames separately.
Averaging the 512 features before a linear head gives the same score as averaging the frame scores.

```python
def encode_batch(model, clips, model_name):
    """Return one feature row per clip, averaging frames for ResNet-18."""
    if model_name == "r3d18":
        return model(clips)
    count, _, frames, _, _ = clips.shape
    images = clips.transpose(1, 2).flatten(0, 1)
    features = model(images)
    return features.reshape(count, frames, -1).mean(dim=1)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 25 | `def encode_batch(model, clips, model_name):` | Take an encoder, a batch of clips and the encoder name. |
| 26 | `"""Return one feature row per clip, averaging frames for ResNet-18."""` | Docstring describing the two encoding paths. |
| 27 | `if model_name == "r3d18":` | Choose the video encoder path for R3D-18. |
| 28 | `return model(clips)` | Encode each full clip and return one feature row per clip. |
| 29 | `count, _, frames, _, _ = clips.shape` | Get the number of clips and frames. `_` ignores dimensions we do not need. |
| 30 | `images = clips.transpose(1, 2).flatten(0, 1)` | Move time next to the batch, then combine those axes into one batch of RGB images. |
| 31 | `features = model(images)` | Run the 2D model on each image to get one feature row per frame. |
| 32 | `return features.reshape(count, frames, -1).mean(dim=1)` | Group the rows by clip and average the frame features along axis 1. |

#### load_bags: reuse saved work

```python
def load_bags(data_root, split_csv, cache_file, device, seed, training=False, model_name="r3d18"):
    """Encode the videos with the selected frozen model, or reuse their features."""
    # If any of these change, the saved features are out of date.
    key = {"split": Path(split_csv).read_text(), "seed": seed, "training": training}
    if model_name == "resnet18":
        key["model"] = model_name  # older keys belong to R3D-18
    if cache_file.is_file():
        saved = torch.load(cache_file, weights_only=True)
        if saved.get("key") == key:
            print(f"Using saved features from {cache_file}")
            return [VideoBag(**bag) for bag in saved["bags"]]
```

| Line | Code | What it does |
| ---: | --- | --- |
| 35 | `def load_bags(data_root, split_csv, cache_file, device, seed, training=False, model_name="r3d18"):` | Load features for one split. The cache path and model name identify the encoder results. |
| 36 | `"""Encode the videos with the selected frozen model, or reuse their features."""` | Docstring describing encoding and cache reuse. |
| 37 | `# If any of these change, the saved features are out of date.` | Comment. |
| 38 | `key = {"split": Path(split_csv).read_text(), "seed": seed, "training": training}` | A description of the inputs: the split file's text, the seed, and whether augmentation is on. |
| 39 | `if model_name == "resnet18":` | Add the encoder name to the cache description for ResNet-18. |
| 40 | `key["model"] = model_name  # older keys belong to R3D-18` | Keep the existing R3D-18 key format while making it impossible to reuse those features for ResNet-18. |
| 41 | `if cache_file.is_file():` | If features were saved before... |
| 42 | `saved = torch.load(cache_file, weights_only=True)` | ...load them. `weights_only=True` refuses files that try to run code. |
| 43 | `if saved.get("key") == key:` | If they were made from the same inputs (`.get` returns nothing instead of failing if there is no key)... |
| 44 | `print(f"Using saved features from {cache_file}")` | ...say so... |
| 45 | `return [VideoBag(**bag) for bag in saved["bags"]]` | ...and return them. `**bag` passes a dictionary's entries as named arguments. |

#### load_bags: prepare the network

```python
    torch.manual_seed(seed)
    if training and model_name == "resnet18":
        build_model()  # advance the crop seed exactly as the R3D-18 run did
        with torch.random.fork_rng(devices=[]):
            model = build_model(model_name)
    else:
        model = build_model(model_name)
    model.fc = nn.Identity()  # output the 512 features instead of 2 class scores
    model.to(device).eval()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 47 | `torch.manual_seed(seed)` | Fixes PyTorch's randomness, so the random crops are the same on every run. |
| 48 | `if training and model_name == "resnet18":` | Match the reference model’s random crop sequence when preparing augmented 2D clips. |
| 49 | `build_model()  # advance the crop seed exactly as the R3D-18 run did` | Initialize R3D-18 and discard it. Initialization consumes the same random draws as the reference run. |
| 50 | `with torch.random.fork_rng(devices=[]):` | Remember the CPU random generator state and restore it when leaving this block. |
| 51 | `model = build_model(model_name)` | Build ResNet-18 inside the block so its initialization leaves the crop sequence intact. |
| 52 | `else:` | For R3D-18 or center-cropped validation, build the selected network directly. |
| 53 | `model = build_model(model_name)` | Load the encoder for the chosen model. |
| 54 | `model.fc = nn.Identity()  # output the 512 features instead of 2 class scores` | `Identity` outputs its input unchanged, so the model now returns the 512 features instead of class scores. |
| 55 | `model.to(device).eval()` | Moves it to the CPU or GPU. `eval()` switches to evaluation mode, so the BatchNorm layers use their stored statistics and do not change. |

#### load_bags: encode every video

```python
    # Skip one random number so training crops match the run in docs/mil_results.md.
    torch.empty((), dtype=torch.int64).random_()

    rows = read_split(split_csv)
    bags = []
    for number, row in enumerate(rows, start=1):
        video_path = Path(data_root) / row["path"]
        clips, windows = video_clips(video_path, training, model_name)
        with torch.no_grad():
            features = [encode_batch(model, batch.to(device), model_name).cpu()
                        for batch in clips.split(CLIPS_PER_BATCH)]
        bags.append({
            "path": row["path"],
            "label": int(row["label"]),
            "features": torch.cat(features),
            "windows": windows,
        })
        print(f"Encoded video {number}/{len(rows)}: {row['path']}", flush=True)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"key": key, "bags": bags}, cache_file)
    return [VideoBag(**bag) for bag in bags]
```

| Line | Code | What it does |
| ---: | --- | --- |
| 57 | `# Skip one random number so training crops match the run in docs/mil_results.md.` | Comment explaining the next line. |
| 58 | `torch.empty((), dtype=torch.int64).random_()` | Draws one random number and throws it away. An earlier version of this code drew one here, so keeping it gives the same random crops, and therefore the same results, as the recorded run. |
| 60 | `rows = read_split(split_csv)` | The videos of this split. |
| 61 | `bags = []` | The results. |
| 62 | `for number, row in enumerate(rows, start=1):` | Loop over them, numbering from 1 for the progress message. |
| 63 | `video_path = Path(data_root) / row["path"]` | Full path = data folder + path from the CSV. |
| 64 | `clips, windows = video_clips(video_path, training, model_name)` | Get this video’s preprocessed clips and their times in seconds. |
| 65 | `with torch.no_grad():` | We are not training this network, so do not record gradients (saves memory and time). |
| 66 | `features = [encode_batch(model, batch.to(device), model_name).cpu()` | Send each batch to the encoder and move the output features back to the CPU. |
| 67 | `for batch in clips.split(CLIPS_PER_BATCH)]` | Limit the number of clips passed to the encoder together. |
| 68 | `bags.append({` | Starts adding this video's record. |
| 69 | `"path": row["path"],` | Its path. |
| 70 | `"label": int(row["label"]),` | Its label, turned from text into a number. |
| 71 | `"features": torch.cat(features),` | Joins the batches into one `(clips, 512)` table. |
| 72 | `"windows": windows,` | Store the time range corresponding to each feature row. |
| 73 | `})` | Ends the record. |
| 74 | `print(f"Encoded video {number}/{len(rows)}: {row['path']}", flush=True)` | Progress message. `flush=True` shows it immediately. |
| 76 | `cache_file.parent.mkdir(parents=True, exist_ok=True)` | Creates the output folder if needed. |
| 77 | `torch.save({"key": key, "bags": bags}, cache_file)` | Saves the features together with the description of their inputs. |
| 78 | `return [VideoBag(**bag) for bag in bags]` | Returns the bags as `VideoBag` objects. |

#### Scoring

The part that is actually MIL.

```python
def clip_scores(head, features):
    """Score each clip: shoplifting output minus normal output."""
    outputs = head(features)
    return outputs[:, 1] - outputs[:, 0]


def bag_scores(head, bags):
    """Score each video with the score of its most suspicious clip (max pooling)."""
    return torch.stack([clip_scores(head, bag.features).max() for bag in bags])
```

| Line | Code | What it does |
| ---: | --- | --- |
| 81 | `def clip_scores(head, features):` | `head` is the small trainable layer; `features` is `(clips, 512)`. |
| 82 | `"""Score each clip: shoplifting output minus normal output."""` | Docstring. |
| 83 | `outputs = head(features)` | Two numbers per clip: column 0 = normal, column 1 = shoplifting. |
| 84 | `return outputs[:, 1] - outputs[:, 0]` | One number per clip. Above 0 means "more likely shoplifting". This is called the *log-odds*. |
| 87 | `def bag_scores(head, bags):` | Takes a list of videos. |
| 88 | `"""Score each video with the score of its most suspicious clip (max pooling)."""` | Docstring. |
| 89 | `return torch.stack([clip_scores(head, bag.features).max() for bag in bags])` | For each video take the **maximum** clip score (max pooling), and stack them into one tensor with one score per video. |

### 4.6 `src/train.py`

Phase 4. Learns the last layer. Run with `python -m src.train`.

#### Imports

```python
"""Train the last layer on video labels, using frozen clip features."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import read_split
from .evaluate import predict_videos, validation_result, video_metrics, write_results
from .mil import bag_scores, load_bags
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Train the last layer on video labels, using frozen clip features."""` | Docstring describing training the head on frozen features from either encoder. |
| 3 | `import argparse` | Command-line options. |
| 4 | `import json` | Writes results as readable text. |
| 5 | `import random` | Shuffling. |
| 6 | `from pathlib import Path` | File paths. |
| 8 | `import torch` | PyTorch. |
| 9 | `from torch import nn` | Layers. |
| 10 | `from torch.nn import functional as F` | Loss functions, conventionally named `F`. |
| 12 | `from .data import read_split` | The CSV reader. |
| 13 | `from .evaluate import predict_videos, validation_result, video_metrics, write_results` | Import the shared scoring, validation and report functions. |
| 14 | `from .mil import bag_scores, load_bags` | Pooling and feature loading from `mil.py`. |

#### check_no_leakage

If the same video were in both sets, the model could remember it and the validation score would be falsely high. This is *data leakage*.

```python
def check_no_leakage(train_csv, val_csv):
    """Stop if a video or a group appears in both training and validation."""
    train_rows = read_split(train_csv)
    val_rows = read_split(val_csv)
    for column in ("path", "group"):
        shared = {row[column] for row in train_rows} & {row[column] for row in val_rows}
        if shared:
            raise ValueError(f"train and validation share a {column}: {sorted(shared)[0]}")
```

| Line | Code | What it does |
| ---: | --- | --- |
| 17 | `def check_no_leakage(train_csv, val_csv):` | Takes the two split files. |
| 18 | `"""Stop if a video or a group appears in both training and validation."""` | Docstring. |
| 19 | `train_rows = read_split(train_csv)` | Training rows. |
| 20 | `val_rows = read_split(val_csv)` | Validation rows. |
| 21 | `for column in ("path", "group"):` | Check the paths, then the groups. |
| 22 | `shared = {row[column] for row in train_rows} & {row[column] for row in val_rows}` | Makes a set of each side's values and keeps only the values found in **both** (`&`). |
| 23 | `if shared:` | A non-empty set means something is shared... |
| 24 | `raise ValueError(f"train and validation share a {column}: {sorted(shared)[0]}")` | ...so stop and name one example. |

#### train_epoch

One *epoch* = one pass over all training videos.

```python
def train_epoch(head, bags, optimizer, batch_size, seed, positive_weight):
    """Go through all training videos once and return the average loss."""
    order = list(range(len(bags)))
    random.Random(seed).shuffle(order)
    total_loss = 0.0
    for first in range(0, len(order), batch_size):
        batch = [bags[i] for i in order[first:first + batch_size]]
        scores = bag_scores(head, batch)
        labels = torch.tensor([bag.label for bag in batch], dtype=torch.float32)
        loss = F.binary_cross_entropy_with_logits(
            scores, labels, pos_weight=torch.tensor(positive_weight)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch)
    return total_loss / len(bags)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 27 | `def train_epoch(head, bags, optimizer, batch_size, seed, positive_weight):` | `head` is the layer being trained; `optimizer` updates it. |
| 28 | `"""Go through all training videos once and return the average loss."""` | Docstring. |
| 29 | `order = list(range(len(bags)))` | The positions 0, 1, 2, ... of the videos. |
| 30 | `random.Random(seed).shuffle(order)` | Shuffle them, repeatably for a given seed. |
| 31 | `total_loss = 0.0` | Running total of the loss. |
| 32 | `for first in range(0, len(order), batch_size):` | Step through the list `batch_size` videos at a time. |
| 33 | `batch = [bags[i] for i in order[first:first + batch_size]]` | The videos of this step. |
| 34 | `scores = bag_scores(head, batch)` | One score per video. |
| 35 | `labels = torch.tensor([bag.label for bag in batch], dtype=torch.float32)` | The correct answers, as decimals. |
| 36 | `loss = F.binary_cross_entropy_with_logits(` | The **loss** measures how wrong the scores are. *Binary cross-entropy* "with logits" applies the sigmoid itself. |
| 37 | `scores, labels, pos_weight=torch.tensor(positive_weight)` | `pos_weight` multiplies the loss of shoplifting videos, to balance unequal class counts. |
| 38 | `)` | Ends the call. |
| 39 | `optimizer.zero_grad()` | Clear the gradients left from the previous step (PyTorch adds them up otherwise). |
| 40 | `loss.backward()` | **Backpropagation**: compute how each weight affected the loss. |
| 41 | `optimizer.step()` | Change the weights a little to reduce the loss. |
| 42 | `total_loss += loss.item() * len(batch)` | `loss` is an average over the batch, so multiply by its size before adding. |
| 43 | `return total_loss / len(bags)` | Average loss per video. |

#### fit_head: setup

```python
def fit_head(train_bags, val_bags, args):
    """Train for several epochs, keep the best one, and report its validation results."""
    positives = sum(bag.label for bag in train_bags)
    positive_weight = (len(train_bags) - positives) / positives  # balances the two classes

    torch.manual_seed(args.seed)
    head = nn.Linear(train_bags[0].features.shape[1], 2)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.output.mkdir(parents=True, exist_ok=True)
    best_f1, best_loss = -1.0, float("inf")
    epochs_without_improvement = 0
```

| Line | Code | What it does |
| ---: | --- | --- |
| 46 | `def fit_head(train_bags, val_bags, args):` | Takes the training videos, validation videos and the command-line settings. |
| 47 | `"""Train for several epochs, keep the best one, and report its validation results."""` | Docstring. |
| 48 | `positives = sum(bag.label for bag in train_bags)` | Number of shoplifting videos (labels are 0 or 1, so the sum counts the 1s). |
| 49 | `positive_weight = (len(train_bags) - positives) / positives  # balances the two classes` | Normal ÷ shoplifting. |
| 51 | `torch.manual_seed(args.seed)` | Same starting weights on every run. |
| 52 | `head = nn.Linear(train_bags[0].features.shape[1], 2)` | The new layer: 512 features in, 2 scores out. |
| 53 | `optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)` | **AdamW** decides how big each update is. `lr` (learning rate) sets the step size; `weight_decay` keeps weights small to reduce overfitting. |
| 55 | `args.output.mkdir(parents=True, exist_ok=True)` | Creates the output folder. |
| 56 | `best_f1, best_loss = -1.0, float("inf")` | Best F1 and best loss so far (deliberately bad starting values). |
| 57 | `epochs_without_improvement = 0` | Counts epochs since the last improvement. |

#### fit_head: the training loop

```python
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            head, train_bags, optimizer, args.batch_size, args.seed + epoch, positive_weight
        )
        predictions = predict_videos(head, val_bags)
        metrics, val_loss = validation_result(predictions)
        f1, threshold = metrics["f1"], metrics["threshold"]
        print(
            f"epoch {epoch:02d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_f1={f1:.4f}  threshold={threshold:.4f}"
        )

        # Higher F1 wins. If F1 is equal, lower validation loss wins.
        if f1 > best_f1 or (f1 == best_f1 and val_loss < best_loss):
            best_f1, best_loss = f1, val_loss
            epochs_without_improvement = 0
            torch.save(
                {"head": head.state_dict(), "threshold": threshold,
                 "settings": {"seed": args.seed, "model": args.model}, "epoch": epoch},
                args.output / "best.pt",
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping.")
                break
```

| Line | Code | What it does |
| ---: | --- | --- |
| 58 | `for epoch in range(1, args.epochs + 1):` | Epochs 1, 2, ..., `args.epochs`. |
| 59 | `train_loss = train_epoch(` | Train once. |
| 60 | `head, train_bags, optimizer, args.batch_size, args.seed + epoch, positive_weight` | The seed differs each epoch, so the video order changes. |
| 61 | `)` | Ends the call. |
| 62 | `predictions = predict_videos(head, val_bags)` | Score the validation videos. |
| 63 | `metrics, val_loss = validation_result(predictions)` | Compute the validation metrics and loss with the shared selection rule. |
| 64 | `f1, threshold = metrics["f1"], metrics["threshold"]` | Read the F1 and threshold from the validation metrics. |
| 65 | `print(` | Starts the progress line. |
| 66 | `f"epoch {epoch:02d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "` | Epoch number and the two losses. `:02d` shows 1 as `01`. |
| 67 | `f"val_f1={f1:.4f}  threshold={threshold:.4f}"` | F1 and threshold. |
| 68 | `)` | Ends the `print`. |
| 70 | `# Higher F1 wins. If F1 is equal, lower validation loss wins.` | Comment. |
| 71 | `if f1 > best_f1 or (f1 == best_f1 and val_loss < best_loss):` | Is this the best epoch so far? |
| 72 | `best_f1, best_loss = f1, val_loss` | Remember the new best values. |
| 73 | `epochs_without_improvement = 0` | Reset the counter. |
| 74 | `torch.save(` | Save a *checkpoint*, a file holding the trained model. |
| 75 | `{"head": head.state_dict(), "threshold": threshold,` | The layer's weights (`state_dict`) and the chosen threshold. |
| 76 | `"settings": {"seed": args.seed, "model": args.model}, "epoch": epoch},` | Save the seed, encoder name and epoch so evaluation can load the same kind of features. |
| 77 | `args.output / "best.pt",` | The file name. |
| 78 | `)` | Ends the save. |
| 79 | `else:` | Not an improvement: |
| 80 | `epochs_without_improvement += 1` | count it. |
| 81 | `if epochs_without_improvement >= args.patience:` | After `patience` epochs in a row without improvement... |
| 82 | `print("Early stopping.")` | ...say so... |
| 83 | `break` | ...and leave the loop (**early stopping**, which limits overfitting). |

#### fit_head: final report

```python
    best = torch.load(args.output / "best.pt", weights_only=True)
    head.load_state_dict(best["head"])
    predictions = predict_videos(head, val_bags)
    metrics = video_metrics(predictions, best["threshold"])
    write_results(args.output, predictions, metrics)
    print(f"Best epoch: {best['epoch']}")
    print(json.dumps(metrics, indent=2))
```

| Line | Code | What it does |
| ---: | --- | --- |
| 85 | `best = torch.load(args.output / "best.pt", weights_only=True)` | Reload the best checkpoint, not the last epoch. |
| 86 | `head.load_state_dict(best["head"])` | Put its weights back into the layer. |
| 87 | `predictions = predict_videos(head, val_bags)` | Predict again with those weights. |
| 88 | `metrics = video_metrics(predictions, best["threshold"])` | Metrics at the saved threshold. |
| 89 | `write_results(args.output, predictions, metrics)` | Save them to files. |
| 90 | `print(f"Best epoch: {best['epoch']}")` | Which epoch won. |
| 91 | `print(json.dumps(metrics, indent=2))` | Print the metrics, indented. |

#### main

The order of the whole training run.

```python
def main():
    """Read the settings, get the features, and train."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--model", choices=("r3d18", "resnet18"), default="r3d18")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8, help="videos per training step")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()
    args.output = args.output or Path(f"data/mil-{args.model}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_csv = Path("splits/train.csv")
    val_csv = Path("splits/val.csv")
    check_no_leakage(train_csv, val_csv)
    train_bags = load_bags(
        args.data_root, train_csv, args.output / "train-features.pt", device, args.seed,
        training=True, model_name=args.model,
    )
    val_bags = load_bags(
        args.data_root, val_csv, args.output / "val-features.pt", device, args.seed,
        model_name=args.model,
    )
    fit_head(train_bags, val_bags, args)


if __name__ == "__main__":
    main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 94 | `def main():` | Runs when the file is started. |
| 95 | `"""Read the settings, get the features, and train."""` | Docstring. |
| 96 | `parser = argparse.ArgumentParser(description=__doc__)` | Creates the option reader. |
| 97 | `parser.add_argument("--data-root", type=Path, default=Path("data"))` | Where the videos are. |
| 98 | `parser.add_argument("--model", choices=("r3d18", "resnet18"), default="r3d18")` | Choose the encoder. R3D-18 remains the default. |
| 99 | `parser.add_argument("--output", type=Path)` | Allow a custom output folder. |
| 100 | `parser.add_argument("--batch-size", type=int, default=8, help="videos per training step")` | Videos per training step. |
| 101 | `parser.add_argument("--epochs", type=int, default=40)` | Maximum number of epochs. |
| 102 | `parser.add_argument("--patience", type=int, default=8)` | How long to wait for an improvement. |
| 103 | `parser.add_argument("--seed", type=int, default=42)` | Randomness seed. |
| 104 | `parser.add_argument("--lr", type=float, default=1e-3)` | Learning rate (`1e-3` = 0.001). |
| 105 | `parser.add_argument("--weight-decay", type=float, default=1e-4)` | Weight decay (0.0001). |
| 106 | `args = parser.parse_args()` | Reads the options. |
| 107 | `args.output = args.output or Path(f"data/mil-{args.model}")` | Use the given folder or the default folder for this model. |
| 109 | `device = "cuda" if torch.cuda.is_available() else "cpu"` | Use a graphics card if there is one, otherwise the processor. |
| 110 | `train_csv = Path("splits/train.csv")` | The fixed training list. |
| 111 | `val_csv = Path("splits/val.csv")` | The fixed validation list. |
| 112 | `check_no_leakage(train_csv, val_csv)` | Refuse to train if they overlap. |
| 113 | `train_bags = load_bags(` | Get training features... |
| 114 | `args.data_root, train_csv, args.output / "train-features.pt", device, args.seed,` | Pass the training paths, device and seed to the feature loader. |
| 115 | `training=True, model_name=args.model,` | Enable training crops and request features from the chosen encoder. |
| 116 | `)` | Ends the call. |
| 117 | `val_bags = load_bags(` | Load or compute validation features. |
| 118 | `args.data_root, val_csv, args.output / "val-features.pt", device, args.seed,` | Use the validation paths and the same device and seed. |
| 119 | `model_name=args.model,` | Use the chosen encoder. The default `training=False` keeps the crop centered. |
| 120 | `)` | Finish the validation feature call. |
| 121 | `fit_head(train_bags, val_bags, args)` | Train. |
| 124 | `if __name__ == "__main__":` | True only when run directly. |
| 125 | `main()` | Start. |

### 4.7 `src/evaluate.py`

Measures how good the model is. `train.py` uses these functions, and `python -m src.evaluate` scores the validation videos again with the saved model.

#### Imports

```python
"""Score videos with a trained model and report the metrics."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

from .mil import clip_scores, load_bags
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Score videos with a trained model and report the metrics."""` | Docstring. |
| 3 | `import argparse` | Command-line options. |
| 4 | `import csv` | CSV writing. |
| 5 | `import json` | JSON writing. |
| 6 | `from dataclasses import asdict, dataclass` | `dataclass` builds the class below; `asdict` turns such an object into a dictionary. |
| 7 | `from pathlib import Path` | File paths. |
| 9 | `import torch` | PyTorch. |
| 10 | `from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score` | Ready-made metric functions from scikit-learn. |
| 11 | `from torch import nn` | Layers. |
| 12 | `from torch.nn import functional as F` | Import PyTorch’s loss functions. |
| 14 | `from .mil import clip_scores, load_bags` | Scoring and feature loading from `mil.py`. |

#### Prediction

The result for one video.

```python
@dataclass
class Prediction:
    """The result for one video, including the time window that decided it."""

    path: str
    label: int
    probability: float
    start_seconds: float
    end_seconds: float
```

| Line | Code | What it does |
| ---: | --- | --- |
| 17 | `@dataclass` | Automatic constructor. |
| 18 | `class Prediction:` | Class name. |
| 19 | `"""The result for one video, including the time window that decided it."""` | Docstring. |
| 21 | `path: str` | Which video. |
| 22 | `label: int` | The true answer. |
| 23 | `probability: float` | The model's estimate that it is shoplifting, 0 to 1. |
| 24 | `start_seconds: float` | Start of the most suspicious window. |
| 25 | `end_seconds: float` | End of that window. |

#### video_prediction

Share the same max-pooling rule across evaluation paths.

```python
def video_prediction(path, label, scores, windows):
    """Turn the highest clip score and its window into a video prediction."""
    score, index = scores.max(dim=0)
    start, end = windows[index.item()]
    return Prediction(path, label, score.sigmoid().item(), start, end)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 28 | `def video_prediction(path, label, scores, windows):` | Take the source details, one score per clip and the corresponding windows. |
| 29 | `"""Turn the highest clip score and its window into a video prediction."""` | Docstring describing the video-level result. |
| 30 | `score, index = scores.max(dim=0)` | Find the highest score and its position in the clip list. |
| 31 | `start, end = windows[index.item()]` | The position is a one-number tensor. Convert it to an integer to find the matching window. |
| 32 | `return Prediction(path, label, score.sigmoid().item(), start, end)` | Apply sigmoid to get a probability and package the result with the window. |

#### predict_videos

```python
@torch.no_grad()
def predict_videos(head, bags):
    """Score every video from its cached clip features."""
    return [video_prediction(bag.path, bag.label, clip_scores(head, bag.features), bag.windows)
            for bag in bags]
```

| Line | Code | What it does |
| ---: | --- | --- |
| 35 | `@torch.no_grad()` | Disable gradient tracking while evaluating the saved features. |
| 36 | `def predict_videos(head, bags):` | Takes the trained layer and the videos. |
| 37 | `"""Score every video from its cached clip features."""` | Docstring for the cached-feature path used by the frozen models. |
| 38 | `return [video_prediction(bag.path, bag.label, clip_scores(head, bag.features), bag.windows)` | Get the clip scores, then make one prediction for the video. |
| 39 | `for bag in bags]` | Repeat for each video bag. |

#### choose_threshold

A probability alone is not a decision. The *threshold* is the cut-off above which we flag a video.

```python
def choose_threshold(predictions):
    """Find the probability cut-off with the best F1. Ties go to the one nearest 0.5."""
    labels = [p.label for p in predictions]
    candidates = sorted({p.probability for p in predictions})

    def rank(threshold):
        decisions = [p.probability >= threshold for p in predictions]
        return round(f1_score(labels, decisions), 10), -abs(threshold - 0.5)

    return max(candidates, key=rank)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 42 | `def choose_threshold(predictions):` | Takes the validation predictions. |
| 43 | `"""Find the probability cut-off with the best F1. Ties go to the one nearest 0.5."""` | Docstring. |
| 44 | `labels = [p.label for p in predictions]` | True labels. |
| 45 | `candidates = sorted({p.probability for p in predictions})` | Only the predicted probabilities need testing as thresholds: between two of them no decision changes. |
| 47 | `def rank(threshold):` | A helper that grades one threshold. |
| 48 | `decisions = [p.probability >= threshold for p in predictions]` | Which videos would be flagged. |
| 49 | `return round(f1_score(labels, decisions), 10), -abs(threshold - 0.5)` | A pair: F1 first; second, the distance from 0.5 made negative, so *closer* counts as *bigger*. Python compares pairs from left to right. Rounding hides tiny decimal errors. |
| 51 | `return max(candidates, key=rank)` | The candidate with the best grade. |

#### video_metrics

The numbers for the report.

```python
def video_metrics(predictions, threshold):
    """Compute the metrics for the shoplifting class at the given threshold."""
    labels = [p.label for p in predictions]
    probabilities = [p.probability for p in predictions]
    decisions = [probability >= threshold for probability in probabilities]
    return {
        "videos": len(labels),
        "shoplifting_videos": sum(labels),
        "threshold": threshold,
        "precision": float(precision_score(labels, decisions, zero_division=0)),
        "recall": float(recall_score(labels, decisions, zero_division=0)),
        "f1": float(f1_score(labels, decisions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, decisions, labels=[0, 1]).tolist(),
    }
```

| Line | Code | What it does |
| ---: | --- | --- |
| 54 | `def video_metrics(predictions, threshold):` | Takes predictions and a threshold. |
| 55 | `"""Compute the metrics for the shoplifting class at the given threshold."""` | Docstring. |
| 56 | `labels = [p.label for p in predictions]` | True labels. |
| 57 | `probabilities = [p.probability for p in predictions]` | Probabilities. |
| 58 | `decisions = [probability >= threshold for probability in probabilities]` | `True` = flagged. |
| 59 | `return {` | Returns a dictionary. |
| 60 | `"videos": len(labels),` | How many videos were scored. |
| 61 | `"shoplifting_videos": sum(labels),` | How many of them really are shoplifting. |
| 62 | `"threshold": threshold,` | The cut-off used. |
| 63 | `"precision": float(precision_score(labels, decisions, zero_division=0)),` | **Precision**: of the flagged videos, how many were really shoplifting. `zero_division=0` gives 0 if nothing was flagged. |
| 64 | `"recall": float(recall_score(labels, decisions, zero_division=0)),` | **Recall**: of the real shoplifting videos, how many were flagged. |
| 65 | `"f1": float(f1_score(labels, decisions, zero_division=0)),` | **F1**: one number combining precision and recall (their harmonic mean). |
| 66 | `"roc_auc": float(roc_auc_score(labels, probabilities)),` | **ROC-AUC**: how well probabilities rank theft above normal, over all thresholds. 0.5 = guessing, 1.0 = perfect. |
| 67 | `"confusion_matrix": confusion_matrix(labels, decisions, labels=[0, 1]).tolist(),` | **Confusion matrix** `[[true negatives, false positives], [false negatives, true positives]]`. |
| 68 | `}` | Ends the dictionary. |

#### validation_result

The two training stages choose the best epoch the same way.

```python
def validation_result(predictions):
    """Return the validation metrics and loss used to pick the best epoch."""
    threshold = choose_threshold(predictions)
    loss = F.binary_cross_entropy(
        torch.tensor([p.probability for p in predictions]),
        torch.tensor([p.label for p in predictions], dtype=torch.float32),
    ).item()
    return video_metrics(predictions, threshold), loss
```

| Line | Code | What it does |
| ---: | --- | --- |
| 71 | `def validation_result(predictions):` | Take predictions from one validation epoch. |
| 72 | `"""Return the validation metrics and loss used to pick the best epoch."""` | Docstring explaining the two results. |
| 73 | `threshold = choose_threshold(predictions)` | Choose the threshold with the best validation F1. |
| 74 | `loss = F.binary_cross_entropy(` | Compute binary cross-entropy on the probabilities to break ties between epochs. |
| 75 | `torch.tensor([p.probability for p in predictions]),` | Put the video probabilities in a tensor. |
| 76 | `torch.tensor([p.label for p in predictions], dtype=torch.float32),` | Put the binary ground-truth labels in a float tensor. |
| 77 | `).item()` | Convert the single loss value to a plain number. |
| 78 | `return video_metrics(predictions, threshold), loss` | Return the metrics at this threshold and the loss. |

#### write_results

```python
def write_results(output, predictions, metrics, name="validation"):
    """Save the metrics as JSON and one CSV row per video."""
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    with open(output / f"{name}_windows.csv", "w", newline="", encoding="utf-8") as file:
        columns = ["path", "label", "probability", "start_seconds", "end_seconds", "predicted_label"]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for p in predictions:
            predicted = int(p.probability >= metrics["threshold"])
            writer.writerow({**asdict(p), "predicted_label": predicted})
```

| Line | Code | What it does |
| ---: | --- | --- |
| 81 | `def write_results(output, predictions, metrics, name="validation"):` | Define the function that saves results. `name` starts the file names. |
| 82 | `"""Save the metrics as JSON and one CSV row per video."""` | Docstring. |
| 83 | `output.mkdir(parents=True, exist_ok=True)` | Creates the folder if needed. |
| 84 | `(output / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")` | Write the metrics as JSON, for example `validation_metrics.json` or `test_metrics.json`. |
| 86 | `with open(output / f"{name}_windows.csv", "w", newline="", encoding="utf-8") as file:` | Open the one-row-per-video table. |
| 87 | `columns = ["path", "label", "probability", "start_seconds", "end_seconds", "predicted_label"]` | Its column names. |
| 88 | `writer = csv.DictWriter(file, fieldnames=columns)` | A writer for dictionaries. |
| 89 | `writer.writeheader()` | Writes the header line. |
| 90 | `for p in predictions:` | For each video... |
| 91 | `predicted = int(p.probability >= metrics["threshold"])` | ...decide 0 or 1 using the threshold... |
| 92 | `writer.writerow({**asdict(p), "predicted_label": predicted})` | ...and write its fields plus that decision. |

#### main

`python -m src.evaluate`

```python
def main():
    """Score the validation videos again with the saved model and threshold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--model", choices=("r3d18", "resnet18"), default="r3d18")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.output = args.output or Path(f"data/mil-{args.model}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    best = torch.load(args.output / "best.pt", weights_only=True)
    bags = load_bags(
        args.data_root, Path("splits/val.csv"), args.output / "val-features.pt",
        device, best["settings"]["seed"],
        model_name=best["settings"].get("model", "r3d18"),
    )
    head = nn.Linear(bags[0].features.shape[1], 2)
    head.load_state_dict(best["head"])
    predictions = predict_videos(head, bags)
    metrics = video_metrics(predictions, best["threshold"])
    write_results(args.output, predictions, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 95 | `def main():` | Runs when the file is started. |
| 96 | `"""Score the validation videos again with the saved model and threshold."""` | Docstring. |
| 97 | `parser = argparse.ArgumentParser(description=__doc__)` | Option reader. |
| 98 | `parser.add_argument("--data-root", type=Path, default=Path("data"))` | Where the videos are. |
| 99 | `parser.add_argument("--model", choices=("r3d18", "resnet18"), default="r3d18")` | Choose the encoder’s default output folder by name. |
| 100 | `parser.add_argument("--output", type=Path)` | Allow a custom output folder containing a saved checkpoint. |
| 101 | `args = parser.parse_args()` | Reads the options. |
| 102 | `args.output = args.output or Path(f"data/mil-{args.model}")` | Choose the folder. Each model has its own default. |
| 104 | `device = "cuda" if torch.cuda.is_available() else "cpu"` | GPU if available. |
| 105 | `best = torch.load(args.output / "best.pt", weights_only=True)` | Loads the saved best model. |
| 106 | `bags = load_bags(` | Get validation features (reused if already saved). |
| 107 | `args.data_root, Path("splits/val.csv"), args.output / "val-features.pt",` | The split file and the features file. |
| 108 | `device, best["settings"]["seed"],` | The same seed as in training. |
| 109 | `model_name=best["settings"].get("model", "r3d18"),` | Use the model name saved with the head. Older checkpoints used R3D-18. |
| 110 | `)` | Ends the call. |
| 111 | `head = nn.Linear(bags[0].features.shape[1], 2)` | An empty layer of the right size. |
| 112 | `head.load_state_dict(best["head"])` | Fill it with the trained weights. |
| 113 | `predictions = predict_videos(head, bags)` | Predict. |
| 114 | `metrics = video_metrics(predictions, best["threshold"])` | Metrics with the **saved** threshold. Nothing is tuned here. |
| 115 | `write_results(args.output, predictions, metrics)` | Write the files. |
| 116 | `print(json.dumps(metrics, indent=2))` | Print the metrics. |
| 119 | `if __name__ == "__main__":` | True only when run directly. |
| 120 | `main()` | Start. |

### 4.8 `tests/test_data.py`

Tests are small programs that check the code does what we think. `python -m pytest` runs every function whose name starts with `test_`; `assert` fails the test if its condition is false. These tests make their own tiny video, so they need no dataset.

#### Setup

```python
"""Tests for the video loading code, using a small generated video."""

import cv2
import numpy as np
import pytest
import torch

from src.data import R3D_MEAN, R3D_STD, clip_windows, preprocess_clip, read_frames, video_clips
from src.finetune import score_clips


@pytest.fixture
def video(tmp_path):
    """40 frames at 8 fps: red on the left, blue on the right, green grows over time."""
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (96, 72))
    for index in range(40):
        frame = np.empty((72, 96, 3), dtype=np.uint8)
        frame[:, :48] = (20, index * 5, 230)  # OpenCV order is blue, green, red
        frame[:, 48:] = (220, index * 5, 30)
        writer.write(frame)
    writer.release()
    return path
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Tests for the video loading code, using a small generated video."""` | Docstring. |
| 3 | `import cv2` | OpenCV, to create a video. |
| 4 | `import numpy as np` | Arrays. |
| 5 | `import pytest` | The test tool. |
| 6 | `import torch` | PyTorch. |
| 8 | `from src.data import R3D_MEAN, R3D_STD, clip_windows, preprocess_clip, read_frames, video_clips` | Import the pixel statistics and the video loading functions. |
| 9 | `from src.finetune import score_clips` | Import the Stage 2 scoring pass. |
| 12 | `@pytest.fixture` | A *fixture*: a helper whose result pytest passes to any test that names it. |
| 13 | `def video(tmp_path):` | `tmp_path` is a fresh temporary folder supplied by pytest. |
| 14 | `"""40 frames at 8 fps: red on the left, blue on the right, green grows over time."""` | Docstring describing the fake video. |
| 15 | `path = tmp_path / "sample.avi"` | Where to create it. |
| 16 | `writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (96, 72))` | A video writer: MJPG format, 8 frames per second, 96 wide, 72 high. |
| 17 | `for index in range(40):` | Make 40 frames. |
| 18 | `frame = np.empty((72, 96, 3), dtype=np.uint8)` | An empty image `(72, 96, 3)` with values 0–255. |
| 19 | `frame[:, :48] = (20, index * 5, 230)  # OpenCV order is blue, green, red` | Fill the left half. Green increases with the frame number, so we can tell frames apart. |
| 20 | `frame[:, 48:] = (220, index * 5, 30)` | Fill the right half. |
| 21 | `writer.write(frame)` | Add the frame to the video. |
| 22 | `writer.release()` | Finish the file. |
| 23 | `return path` | Give its path to the test. |

#### Windows

```python
def test_windows_cover_the_whole_video(video):
    fps, windows = clip_windows(video)
    assert fps == 8
    assert windows == [(0, 16), (16, 32), (24, 40)]
```

| Line | Code | What it does |
| ---: | --- | --- |
| 26 | `def test_windows_cover_the_whole_video(video):` | Test name says what is checked. |
| 27 | `fps, windows = clip_windows(video)` | Run the function. |
| 28 | `assert fps == 8` | The frame rate is read correctly. |
| 29 | `assert windows == [(0, 16), (16, 32), (24, 40)]` | 40 frames with 16-frame windows: two full ones plus one covering the end. |

#### Colours and shape

```python
def test_frames_become_a_normalized_rgb_tensor(video):
    clip = preprocess_clip(read_frames(video, 16, 32))  # green starts at 16 * 5 = 80 here
    assert clip.shape == (3, 16, 112, 112)

    # Undo the normalization and check that the left side really is red.
    pixel = (clip[:, 0, 56, 12] * torch.tensor(R3D_STD) + torch.tensor(R3D_MEAN)) * 255
    torch.testing.assert_close(pixel, torch.tensor([230.0, 80.0, 20.0]), rtol=0, atol=5)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 32 | `def test_frames_become_a_normalized_rgb_tensor(video):` | Checks the final tensor. |
| 33 | `clip = preprocess_clip(read_frames(video, 16, 32))  # green starts at 16 * 5 = 80 here` | Read frames 16–31 and preprocess them without randomness. |
| 34 | `assert clip.shape == (3, 16, 112, 112)` | The shape the model needs. |
| 36 | `# Undo the normalization and check that the left side really is red.` | Comment. |
| 37 | `pixel = (clip[:, 0, 56, 12] * torch.tensor(R3D_STD) + torch.tensor(R3D_MEAN)) * 255` | Takes one pixel of the first frame and reverses the normalization. |
| 38 | `torch.testing.assert_close(pixel, torch.tensor([230.0, 80.0, 20.0]), rtol=0, atol=5)` | It should be red 230, green 80, blue 20, within 5 (video compression changes colours slightly). |

#### ImageNet normalization

Use the generated video to check the 2D model’s colors.

```python
def test_resnet_uses_imagenet_normalization(video):
    clip = preprocess_clip(read_frames(video, 16, 32), model_name="resnet18")
    pixel = clip[:, 0, 56, 12]
    rgb = (pixel * torch.tensor([0.229, 0.224, 0.225]) + torch.tensor([0.485, 0.456, 0.406])) * 255
    torch.testing.assert_close(rgb, torch.tensor([230.0, 80.0, 20.0]), rtol=0, atol=5)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 41 | `def test_resnet_uses_imagenet_normalization(video):` | Check the 2D preprocessing on the generated video. |
| 42 | `clip = preprocess_clip(read_frames(video, 16, 32), model_name="resnet18")` | Read the same frames, this time with the ResNet-18 settings. |
| 43 | `pixel = clip[:, 0, 56, 12]` | Take the three channel values from one pixel in the first frame. |
| 44 | `rgb = (pixel * torch.tensor([0.229, 0.224, 0.225]) + torch.tensor([0.485, 0.456, 0.406])) * 255` | Undo the ImageNet normalization and return to the 0–255 range. |
| 45 | `torch.testing.assert_close(rgb, torch.tensor([230.0, 80.0, 20.0]), rtol=0, atol=5)` | Check the expected RGB values, allowing for small changes from video compression. |

#### Short windows

```python
def test_short_window_repeats_frames_in_order(video):
    frames = read_frames(video, 2, 4)
    assert frames.shape == (16, 128, 171, 3)
    assert np.all(frames[:8] == frames[0])
    assert np.all(frames[8:] == frames[-1])
    assert frames[0, 64, 21, 1] < frames[-1, 64, 21, 1]
```

| Line | Code | What it does |
| ---: | --- | --- |
| 48 | `def test_short_window_repeats_frames_in_order(video):` | A window with only 2 frames. |
| 49 | `frames = read_frames(video, 2, 4)` | Ask for its 16 frames. |
| 50 | `assert frames.shape == (16, 128, 171, 3)` | Still 16 of them. |
| 51 | `assert np.all(frames[:8] == frames[0])` | The first 8 are copies of the first frame. |
| 52 | `assert np.all(frames[8:] == frames[-1])` | The last 8 are copies of the second. |
| 53 | `assert frames[0, 64, 21, 1] < frames[-1, 64, 21, 1]` | Green increased, so time order is preserved. |

#### Augmentation

```python
def test_training_uses_the_same_crop_and_flip_on_every_frame(monkeypatch):
    frame = np.zeros((128, 171, 3), dtype=np.uint8)
    frame[:, :, 0] = np.arange(171)
    frame[:, :, 1] = np.arange(128)[:, None]
    frames = np.stack([frame] * 16)

    # Replace the random functions so we know the crop position and that it flips.
    choices = iter((torch.tensor(5), torch.tensor(7)))
    monkeypatch.setattr(torch, "randint", lambda *args: next(choices))
    monkeypatch.setattr(torch, "rand", lambda *args: torch.tensor(0.25))
    clip = preprocess_clip(frames, training=True)

    mean = torch.tensor(R3D_MEAN).view(3, 1, 1, 1)
    std = torch.tensor(R3D_STD).view(3, 1, 1, 1)
    pixels = ((clip * std + mean) * 255).round().permute(1, 2, 3, 0).numpy()
    expected = frame[5:117, 7:119][:, ::-1]
    np.testing.assert_array_equal(pixels, np.stack([expected] * 16))
```

| Line | Code | What it does |
| ---: | --- | --- |
| 56 | `def test_training_uses_the_same_crop_and_flip_on_every_frame(monkeypatch):` | `monkeypatch` temporarily replaces functions during a test. |
| 57 | `frame = np.zeros((128, 171, 3), dtype=np.uint8)` | A black image at the resized size. |
| 58 | `frame[:, :, 0] = np.arange(171)` | Red channel = column number. |
| 59 | `frame[:, :, 1] = np.arange(128)[:, None]` | Green channel = row number, so every pixel tells us where it came from. |
| 60 | `frames = np.stack([frame] * 16)` | 16 identical frames. |
| 62 | `# Replace the random functions so we know the crop position and that it flips.` | Comment. |
| 63 | `choices = iter((torch.tensor(5), torch.tensor(7)))` | The "random" values to hand out: top 5, then left 7. |
| 64 | `monkeypatch.setattr(torch, "randint", lambda *args: next(choices))` | `torch.randint` now returns those. |
| 65 | `monkeypatch.setattr(torch, "rand", lambda *args: torch.tensor(0.25))` | `torch.rand` now returns 0.25, below 0.5, so the clip is flipped. |
| 66 | `clip = preprocess_clip(frames, training=True)` | Run with augmentation on. |
| 68 | `mean = torch.tensor(R3D_MEAN).view(3, 1, 1, 1)` | Means. |
| 69 | `std = torch.tensor(R3D_STD).view(3, 1, 1, 1)` | Standard deviations. |
| 70 | `pixels = ((clip * std + mean) * 255).round().permute(1, 2, 3, 0).numpy()` | Undo the normalization and reorder back to `(frames, height, width, colour)`. |
| 71 | `expected = frame[5:117, 7:119][:, ::-1]` | What we should get: rows 5–116, columns 7–118, mirrored. |
| 72 | `np.testing.assert_array_equal(pixels, np.stack([expected] * 16))` | All 16 frames must match exactly. |

#### Stage 2 scoring

Compare the small-batch preview with a single pass on generated clips.

```python
def test_stage2_scores_all_generated_windows_without_gradients(video):
    clips, windows = video_clips(video)
    model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool3d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2))
    scores = score_clips(model, clips, "cpu")
    outputs = model(clips)
    assert windows == [(0, 2), (2, 4), (3, 5)]
    assert not scores.requires_grad
    torch.testing.assert_close(scores, outputs[:, 1] - outputs[:, 0])
```

| Line | Code | What it does |
| ---: | --- | --- |
| 75 | `def test_stage2_scores_all_generated_windows_without_gradients(video):` | Check that Stage 2 scores all windows from a generated file. |
| 76 | `clips, windows = video_clips(video)` | Load the tensor clips and their time ranges. |
| 77 | `model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool3d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2))` | Build a tiny classifier with global average pooling. It needs no pretrained weights. |
| 78 | `scores = score_clips(model, clips, "cpu")` | Call the Stage 2 pass with gradient tracking disabled. |
| 79 | `outputs = model(clips)` | Compute the two reference logits for each clip in one pass. |
| 80 | `assert windows == [(0, 2), (2, 4), (3, 5)]` | Check that the time ranges include the last part of the video. |
| 81 | `assert not scores.requires_grad` | Verify the scoring pass made no gradient graph. |
| 82 | `torch.testing.assert_close(scores, outputs[:, 1] - outputs[:, 0])` | Check the same Shoplifting-minus-Normal score as the one-pass calculation. |

### 4.9 `tests/test_mil.py`

Checks the model-side logic with made-up features instead of real videos.

#### Setup

```python
"""Tests for max pooling, the metrics, the training loop and the leakage check."""

import pytest
import torch
from torch import nn

from src.evaluate import choose_threshold, predict_videos, video_metrics
from src.mil import VideoBag, bag_scores, encode_batch
from src.train import check_no_leakage, train_epoch
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Tests for max pooling, the metrics, the training loop and the leakage check."""` | Docstring. |
| 3 | `import pytest` | Test tool. |
| 4 | `import torch` | PyTorch. |
| 5 | `from torch import nn` | Layers. |
| 7 | `from src.evaluate import choose_threshold, predict_videos, video_metrics` | Functions from `evaluate.py`. |
| 8 | `from src.mil import VideoBag, bag_scores, encode_batch` | Import the bag record, the pooling function and the clip encoder. |
| 9 | `from src.train import check_no_leakage, train_epoch` | Functions from `train.py`. |

#### Frame averaging

Check the 2D pooling with small tensors.

```python
def test_resnet_averages_each_clips_frame_features():
    clips = torch.arange(12.0).reshape(2, 3, 2, 1, 1)
    model = nn.Flatten()
    features = encode_batch(model, clips, "resnet18")
    torch.testing.assert_close(features, torch.tensor([[0.5, 2.5, 4.5], [6.5, 8.5, 10.5]]))
```

| Line | Code | What it does |
| ---: | --- | --- |
| 12 | `def test_resnet_averages_each_clips_frame_features():` | Check that the 2D path averages frames separately for each clip. |
| 13 | `clips = torch.arange(12.0).reshape(2, 3, 2, 1, 1)` | Make two tiny clips with three channels and two frames each. |
| 14 | `model = nn.Flatten()` | Use a layer that exposes the channel values as features, with no pretrained weights. |
| 15 | `features = encode_batch(model, clips, "resnet18")` | Run the frame-by-frame path on the two clips. |
| 16 | `torch.testing.assert_close(features, torch.tensor([[0.5, 2.5, 4.5], [6.5, 8.5, 10.5]]))` | Check the expected mean values for both clips. |

#### Max pooling and metrics

```python
def test_each_video_gets_the_score_of_its_best_clip():
    head = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.0], [1.0]]))  # score = the feature itself
    bags = [
        VideoBag("theft", 1, torch.tensor([[-2.0], [3.0], [-1.0]]), [(0, 2), (2, 4), (3, 5)]),
        VideoBag("normal", 0, torch.tensor([[-3.0], [-2.0]]), [(0, 2), (2, 4)]),
    ]
    torch.testing.assert_close(bag_scores(head, bags), torch.tensor([3.0, -2.0]))

    predictions = predict_videos(head, bags)
    assert (predictions[0].start_seconds, predictions[0].end_seconds) == (2, 4)
    metrics = video_metrics(predictions, choose_threshold(predictions))
    assert metrics["f1"] == metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == [[1, 0], [0, 1]]
```

| Line | Code | What it does |
| ---: | --- | --- |
| 19 | `def test_each_video_gets_the_score_of_its_best_clip():` | One theft video and one normal video. |
| 20 | `head = nn.Linear(1, 2, bias=False)` | A tiny layer: 1 input, 2 outputs, no bias. |
| 21 | `with torch.no_grad():` | Editing weights by hand must not record gradients. |
| 22 | `head.weight.copy_(torch.tensor([[0.0], [1.0]]))  # score = the feature itself` | Sets the weights so a clip's score equals its single feature. |
| 23 | `bags = [` | Two bags. |
| 24 | `VideoBag("theft", 1, torch.tensor([[-2.0], [3.0], [-1.0]]), [(0, 2), (2, 4), (3, 5)]),` | The theft video has one high clip (3.0) in the middle. |
| 25 | `VideoBag("normal", 0, torch.tensor([[-3.0], [-2.0]]), [(0, 2), (2, 4)]),` | The normal video has only low clips. |
| 26 | `]` | Ends the list. |
| 27 | `torch.testing.assert_close(bag_scores(head, bags), torch.tensor([3.0, -2.0]))` | Each video's score must be its maximum: 3 and −2. |
| 29 | `predictions = predict_videos(head, bags)` | Get predictions. |
| 30 | `assert (predictions[0].start_seconds, predictions[0].end_seconds) == (2, 4)` | The reported window must be the one with the high score. |
| 31 | `metrics = video_metrics(predictions, choose_threshold(predictions))` | Choose a threshold and compute metrics. |
| 32 | `assert metrics["f1"] == metrics["roc_auc"] == 1.0` | The two videos are separated perfectly. |
| 33 | `assert metrics["confusion_matrix"] == [[1, 0], [0, 1]]` | One true negative, one true positive, no mistakes. |

#### The model can learn

This is the Phase 4 goal: the model can overfit about 8 clips.

```python
def test_model_can_overfit_eight_videos():
    bags = [
        VideoBag(str(i), i % 2, torch.tensor([[float(2 * (i % 2) - 1)]]), [(0, 2)])
        for i in range(8)
    ]
    head = nn.Linear(1, 2)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.1, weight_decay=0)

    losses = [train_epoch(head, bags, optimizer, 4, epoch, 1.0) for epoch in range(1, 25)]
    assert losses[-1] < losses[0] / 10
    assert video_metrics(predict_videos(head, bags), 0.5)["f1"] == 1.0
```

| Line | Code | What it does |
| ---: | --- | --- |
| 36 | `def test_model_can_overfit_eight_videos():` | If training cannot even memorise 8 easy examples, something is broken. |
| 37 | `bags = [` | Starts a list. |
| 38 | `VideoBag(str(i), i % 2, torch.tensor([[float(2 * (i % 2) - 1)]]), [(0, 2)])` | Video `i`: label alternates 0/1, and its feature is −1 for normal, +1 for theft. |
| 39 | `for i in range(8)` | Make 8 of them. |
| 40 | `]` | Ends the list. |
| 41 | `head = nn.Linear(1, 2)` | A tiny layer. |
| 42 | `with torch.no_grad():` | Without gradients... |
| 43 | `head.weight.zero_()` | ...set the weights to zero... |
| 44 | `head.bias.zero_()` | ...and the bias, so the start is always the same. |
| 45 | `optimizer = torch.optim.AdamW(head.parameters(), lr=0.1, weight_decay=0)` | A large learning rate, no weight decay. |
| 47 | `losses = [train_epoch(head, bags, optimizer, 4, epoch, 1.0) for epoch in range(1, 25)]` | Train 24 epochs and keep each loss. |
| 48 | `assert losses[-1] < losses[0] / 10` | The loss must fall to less than a tenth. |
| 49 | `assert video_metrics(predict_videos(head, bags), 0.5)["f1"] == 1.0` | And all 8 videos must be classified correctly. |

#### Leakage check

```python
def test_shared_group_is_rejected(tmp_path):
    train = tmp_path / "train.csv"
    val = tmp_path / "val.csv"
    train.write_text("path,label,group\na.mp4,1,shared\n")
    val.write_text("path,label,group\nb.mp4,1,shared\n")
    with pytest.raises(ValueError, match="share a group"):
        check_no_leakage(train, val)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 52 | `def test_shared_group_is_rejected(tmp_path):` | Two files sharing a group. |
| 53 | `train = tmp_path / "train.csv"` | Path for a fake training list. |
| 54 | `val = tmp_path / "val.csv"` | Path for a fake validation list. |
| 55 | `train.write_text("path,label,group\na.mp4,1,shared\n")` | A video in group `shared`. |
| 56 | `val.write_text("path,label,group\nb.mp4,1,shared\n")` | A different video in the same group. |
| 57 | `with pytest.raises(ValueError, match="share a group"):` | The next line *must* raise this error, or the test fails. |
| 58 | `check_no_leakage(train, val)` | Run the check. |

### 4.10 `tests/test_make_splits.py`

Protects the saved splits. Run from the project folder, because these tests read `splits/`.

#### The whole file

```python
"""Tests for the train/validation/test splits."""

from itertools import combinations

import pytest

from src.data import read_split
from src.make_splits import assign_groups, write_splits


def test_code_reproduces_the_saved_splits():
    splits = assign_groups(read_split("splits/groups.csv"), seed=42)
    for name, videos in splits.items():
        assert videos == read_split(f"splits/{name}.csv")


def test_saved_splits_share_no_video_or_group():
    saved = [read_split(f"splits/{name}.csv") for name in ("train", "val", "test")]
    for first, second in combinations(saved, 2):
        for column in ("path", "group"):
            assert {row[column] for row in first}.isdisjoint(row[column] for row in second)


def test_saved_split_is_not_overwritten(tmp_path):
    write_splits(tmp_path, {"val": []})
    with pytest.raises(FileExistsError):
        write_splits(tmp_path, {"val": []})
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Tests for the train/validation/test splits."""` | Docstring. |
| 3 | `from itertools import combinations` | `combinations` lists every pair from a list. |
| 5 | `import pytest` | Test tool. |
| 7 | `from src.data import read_split` | CSV reader. |
| 8 | `from src.make_splits import assign_groups, write_splits` | Functions being tested. |
| 11 | `def test_code_reproduces_the_saved_splits():` | Can we still recreate the committed files? |
| 12 | `splits = assign_groups(read_split("splits/groups.csv"), seed=42)` | Run the division again with seed 42. |
| 13 | `for name, videos in splits.items():` | For each split... |
| 14 | `assert videos == read_split(f"splits/{name}.csv")` | ...it must equal the saved file, row for row. |
| 17 | `def test_saved_splits_share_no_video_or_group():` | Is there any overlap? |
| 18 | `saved = [read_split(f"splits/{name}.csv") for name in ("train", "val", "test")]` | Load the three saved files. |
| 19 | `for first, second in combinations(saved, 2):` | Each pair: train/val, train/test, val/test. |
| 20 | `for column in ("path", "group"):` | Check paths and groups. |
| 21 | `assert {row[column] for row in first}.isdisjoint(row[column] for row in second)` | `isdisjoint` means "nothing in common". |
| 24 | `def test_saved_split_is_not_overwritten(tmp_path):` | Saved splits must be safe. |
| 25 | `write_splits(tmp_path, {"val": []})` | Write once into a temporary folder. |
| 26 | `with pytest.raises(FileExistsError):` | Writing again must fail... |
| 27 | `write_splits(tmp_path, {"val": []})` | ...with "file already exists". |

### 4.11 `requirements.txt`

The libraries to install with `pip install -r requirements.txt`.

#### Libraries

```text
torch
torchvision
opencv-python
numpy
scikit-learn
matplotlib
pytest
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `torch` | PyTorch: tensors, training. |
| 2 | `torchvision` | Video models, including R3D-18. |
| 3 | `opencv-python` | OpenCV: reads videos (imported as `cv2`). |
| 4 | `numpy` | Numeric arrays. |
| 5 | `scikit-learn` | Metrics such as F1 (imported as `sklearn`). |
| 6 | `matplotlib` | Draws the frames in notebook 03. |
| 7 | `pytest` | Runs the tests. |

### 4.12 `.gitignore`

Files Git must not commit.

#### Ignored paths

```text
data/
*.mp4
*.avi
*.pt
*.pth
__pycache__/
.ipynb_checkpoints/
.venv/
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `data/` | The videos and training outputs. |
| 2 | `*.mp4` | Any video... |
| 3 | `*.avi` | ...of these types. |
| 4 | `*.pt` | Saved model and feature files... |
| 5 | `*.pth` | ...of these types. |
| 6 | `__pycache__/` | Python's compiled cache. |
| 7 | `.ipynb_checkpoints/` | Jupyter's autosave folder. |
| 8 | `.venv/` | The local virtual environment. |

### 4.13 Notebook setup cell

Notebooks 01 through 08 start with this same cell, so it is explained once. It lets the notebook find the project code and videos. Notebook 09 has its own setup for the private Kaggle inputs.

#### Setup cell

```python
import os
import sys
from pathlib import Path

# Move to the project folder, wherever the notebook was started from.
for folder in (Path.cwd(), Path.cwd().parent, Path("/kaggle/working/ShopliftingProject")):
    if (folder / "src").is_dir():
        os.chdir(folder)
        break
sys.path.insert(0, os.getcwd())

# The videos are in data/ on your computer, or under /kaggle/input on Kaggle.
DATA_ROOT = Path("data")
if Path("/kaggle/input").is_dir():
    DATA_ROOT = next(Path("/kaggle/input").rglob("Dataset")).parent
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `import os` | `os` can change the current folder. |
| 2 | `import sys` | `sys` gives access to Python's own settings, such as where it looks for code. |
| 3 | `from pathlib import Path` | File paths. |
| 5 | `# Move to the project folder, wherever the notebook was started from.` | Comment. |
| 6 | `for folder in (Path.cwd(), Path.cwd().parent, Path("/kaggle/working/ShopliftingProject")):` | Try three places in turn: the current folder, the one above it (if started inside `notebooks/`), and the usual folder on Kaggle. |
| 7 | `if (folder / "src").is_dir():` | The project folder is the one that contains `src`. |
| 8 | `os.chdir(folder)` | Move there, so paths like `splits/train.csv` work. |
| 9 | `break` | Stop looking. |
| 10 | `sys.path.insert(0, os.getcwd())` | Add the project folder to the places Python searches, so `import src...` works. |
| 12 | `# The videos are in data/ on your computer, or under /kaggle/input on Kaggle.` | Comment. |
| 13 | `DATA_ROOT = Path("data")` | The normal data folder. |
| 14 | `if Path("/kaggle/input").is_dir():` | This folder exists only on Kaggle. |
| 15 | `DATA_ROOT = next(Path("/kaggle/input").rglob("Dataset")).parent` | Search the attached datasets for the folder named `Dataset` and use the folder that holds it. `next` takes the first match. |

### 4.14 `notebooks/01_inspect_data.ipynb`

Check the raw videos. Uses `src/inspect_data.py`.

#### Cell: check the videos

```python
from src.inspect_data import inspect_video, print_summary

SCAN_ALL = False

paths = []
for label in ("Normal", "Shoplifting"):
    found = sorted((DATA_ROOT / "Dataset" / label).glob("*.mp4"))
    paths += found if SCAN_ALL else found[:2]

print_summary([inspect_video(path) for path in paths])
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `from src.inspect_data import inspect_video, print_summary` | Borrow the two functions from the source file. |
| 3 | `SCAN_ALL = False` | `False` checks only 4 videos, which is quick. `True` checks all of them. |
| 5 | `paths = []` | The videos to check. |
| 6 | `for label in ("Normal", "Shoplifting"):` | Once per class. |
| 7 | `found = sorted((DATA_ROOT / "Dataset" / label).glob("*.mp4"))` | All `.mp4` files of that class, in a fixed order. |
| 8 | `paths += found if SCAN_ALL else found[:2]` | Add all of them, or only the first two (`[:2]`). |
| 10 | `print_summary([inspect_video(path) for path in paths])` | Inspect each video and print the report. |

### 4.15 `notebooks/02_make_splits.ipynb`

Prove that the saved splits come from the code and do not overlap. Uses `src/make_splits.py`; writes nothing.

#### Cell: reproduce and check

```python
from itertools import combinations

from src.data import read_split
from src.make_splits import assign_groups

splits = assign_groups(read_split("splits/groups.csv"), seed=42)

for name, videos in splits.items():
    assert videos == read_split(f"splits/{name}.csv")
    theft = sum(video["label"] == "1" for video in videos)
    print(f"{name}: {len(videos)} videos ({theft} shoplifting)")

for first, second in combinations(splits.values(), 2):
    assert {video["group"] for video in first}.isdisjoint(video["group"] for video in second)
print("No group is shared between splits.")
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `from itertools import combinations` | Lists every pair from a list. |
| 3 | `from src.data import read_split` | The CSV reader. |
| 4 | `from src.make_splits import assign_groups` | The dividing function. |
| 6 | `splits = assign_groups(read_split("splits/groups.csv"), seed=42)` | Divide the videos again with the same seed. |
| 8 | `for name, videos in splits.items():` | For each split... |
| 9 | `assert videos == read_split(f"splits/{name}.csv")` | ...it must be identical to the saved file, otherwise `assert` stops with an error. |
| 10 | `theft = sum(video["label"] == "1" for video in videos)` | Count its shoplifting videos. |
| 11 | `print(f"{name}: {len(videos)} videos ({theft} shoplifting)")` | Print a summary line. |
| 13 | `for first, second in combinations(splits.values(), 2):` | Every pair of splits. |
| 14 | `assert {video["group"] for video in first}.isdisjoint(video["group"] for video in second)` | Their groups must have nothing in common. |
| 15 | `print("No group is shared between splits.")` | Reached only if every check passed. |

#### Cell: check for shared footage (optional)

```python
CHECK_OVERLAP = False

if CHECK_OVERLAP:
    from src import check_overlap

    sys.argv = ["check_overlap", "--data-root", str(DATA_ROOT)]
    check_overlap.main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `CHECK_OVERLAP = False` | Off by default, because comparing every pair is slow. |
| 3 | `if CHECK_OVERLAP:` | Run the check only when switched on. |
| 4 | `from src import check_overlap` | Import the script that compares videos. |
| 6 | `sys.argv = ["check_overlap", "--data-root", str(DATA_ROOT)]` | Set its arguments. Without `--write-groups` it only reports. |
| 7 | `check_overlap.main()` | Print every overlapping pair that crosses a split border, and the total. |

### 4.16 `notebooks/03_data.ipynb`

See what the model receives. Uses `src/data.py`. Needs the dataset.

#### Cell: load one clip

```python
import torch

from src.data import R3D_MEAN, R3D_STD, clip_windows, preprocess_clip, read_frames, read_split

row = read_split("splits/train.csv")[0]
video_path = DATA_ROOT / row["path"]
fps, windows = clip_windows(video_path)
start, end = windows[0]
clip = preprocess_clip(read_frames(video_path, start, end))

print(f"{row['path']}: label {row['label']}, {len(windows)} windows, clip shape {tuple(clip.shape)}")
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `import torch` | PyTorch. |
| 3 | `from src.data import R3D_MEAN, R3D_STD, clip_windows, preprocess_clip, read_frames, read_split` | Settings and functions from the source file. |
| 5 | `row = read_split("splits/train.csv")[0]` | The first video of the training list (position 0). |
| 6 | `video_path = DATA_ROOT / row["path"]` | Its full path. |
| 7 | `fps, windows = clip_windows(video_path)` | Its frame rate and windows. |
| 8 | `start, end = windows[0]` | The first window. |
| 9 | `clip = preprocess_clip(read_frames(video_path, start, end))` | Read its 16 frames and preprocess them (no random changes, because `training` is not given). |
| 11 | `print(f"{row['path']}: label {row['label']}, {len(windows)} windows, clip shape {tuple(clip.shape)}")` | Print the video, its label, the number of windows and the clip's shape. |

#### Cell: show the frames

```python
import matplotlib.pyplot as plt

mean = torch.tensor(R3D_MEAN).view(3, 1, 1, 1)
std = torch.tensor(R3D_STD).view(3, 1, 1, 1)
frames = (clip * std + mean).clamp(0, 1).permute(1, 2, 3, 0).numpy()

figure, axes = plt.subplots(4, 4, figsize=(6, 6))
for axis, frame in zip(axes.flat, frames):
    axis.imshow(frame)
    axis.axis("off")
plt.show()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `import matplotlib.pyplot as plt` | The plotting library. |
| 3 | `mean = torch.tensor(R3D_MEAN).view(3, 1, 1, 1)` | The means, shaped so each applies to its colour channel. |
| 4 | `std = torch.tensor(R3D_STD).view(3, 1, 1, 1)` | The standard deviations. |
| 5 | `frames = (clip * std + mean).clamp(0, 1).permute(1, 2, 3, 0).numpy()` | Undo the normalization, keep values within 0 to 1 (`clamp`), and reorder to `(frames, height, width, colour)` as the plotting library expects. |
| 7 | `figure, axes = plt.subplots(4, 4, figsize=(6, 6))` | A grid of 4 × 4 pictures for the 16 frames. |
| 8 | `for axis, frame in zip(axes.flat, frames):` | Pair each square of the grid with a frame. |
| 9 | `axis.imshow(frame)` | Draw the frame. |
| 10 | `axis.axis("off")` | Hide the axis numbers. |
| 11 | `plt.show()` | Show the figure. |

### 4.17 `notebooks/04_model.ipynb`

Load the network and check its shapes. Uses `src/model.py`. The first run needs internet to download the weights.

#### Cell: build and try the model

```python
import torch

from src.model import build_model

model = build_model().eval()
with torch.no_grad():
    outputs = model(torch.zeros(1, 3, 16, 112, 112))

print("Trainable:", [name for name, p in model.named_parameters() if p.requires_grad])
print("Output shape:", tuple(outputs.shape))
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `import torch` | PyTorch. |
| 3 | `from src.model import build_model` | The model builder. |
| 5 | `model = build_model().eval()` | Build the model and switch to evaluation mode. |
| 6 | `with torch.no_grad():` | No gradients are needed. |
| 7 | `outputs = model(torch.zeros(1, 3, 16, 112, 112))` | Feed it one all-black clip: 1 clip, 3 colours, 16 frames, 112 × 112. |
| 9 | `print("Trainable:", [name for name, p in model.named_parameters() if p.requires_grad])` | Lists the parts that will learn. Only the new last layer should appear: `fc.weight` and `fc.bias`. |
| 10 | `print("Output shape:", tuple(outputs.shape))` | Should be `(1, 2)`: one clip, two scores. |

### 4.18 `notebooks/05_mil.ipynb`

Watch max pooling work. Uses `src/mil.py`.

#### Cell: a made-up example

```python
import torch
from torch import nn

from src.mil import VideoBag, bag_scores, load_bags

head = nn.Linear(1, 2, bias=False)
with torch.no_grad():
    head.weight.copy_(torch.tensor([[0.0], [1.0]]))

bags = [
    VideoBag("theft", 1, torch.tensor([[-2.0], [3.0], [-1.0]]), [(0, 2), (2, 4), (4, 6)]),
    VideoBag("normal", 0, torch.tensor([[-3.0], [-2.0]]), [(0, 2), (2, 4)]),
]
scores = bag_scores(head, bags).detach()
print("Video scores:", scores.tolist())
print("Probabilities:", scores.sigmoid().tolist())
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `import torch` | PyTorch. |
| 2 | `from torch import nn` | Layers. |
| 4 | `from src.mil import VideoBag, bag_scores, load_bags` | The bag class and functions. |
| 6 | `head = nn.Linear(1, 2, bias=False)` | A tiny layer: 1 number in, 2 scores out. |
| 7 | `with torch.no_grad():` | Editing weights by hand. |
| 8 | `head.weight.copy_(torch.tensor([[0.0], [1.0]]))` | Makes each clip's score equal to its single number. |
| 10 | `bags = [` | Starts the list of videos. |
| 11 | `VideoBag("theft", 1, torch.tensor([[-2.0], [3.0], [-1.0]]), [(0, 2), (2, 4), (4, 6)]),` | A theft video with three clips. The middle one (3.0) is suspicious. |
| 12 | `VideoBag("normal", 0, torch.tensor([[-3.0], [-2.0]]), [(0, 2), (2, 4)]),` | A normal video with two low clips. |
| 13 | `]` | Ends the list. |
| 14 | `scores = bag_scores(head, bags).detach()` | One score per video: the maximum of its clips. `detach` drops the gradient information. |
| 15 | `print("Video scores:", scores.tolist())` | Prints `[3.0, -2.0]`. |
| 16 | `print("Probabilities:", scores.sigmoid().tolist())` | As probabilities: about 0.95 and 0.12. |

#### Cell: encode the validation videos (optional)

```python
ENCODE_VALIDATION = False

if ENCODE_VALIDATION:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_file = Path("data/notebooks/mil-r3d18/val-features.pt")
    bags = load_bags(DATA_ROOT, "splits/val.csv", cache_file, device, seed=42)
    print(f"{len(bags)} videos, first one has features of shape {tuple(bags[0].features.shape)}")
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `ENCODE_VALIDATION = False` | Switched off because it takes a few minutes. |
| 3 | `if ENCODE_VALIDATION:` | Runs only when switched on. |
| 4 | `device = "cuda" if torch.cuda.is_available() else "cpu"` | GPU if available. |
| 5 | `cache_file = Path("data/notebooks/mil-r3d18/val-features.pt")` | Where to save the features. |
| 6 | `bags = load_bags(DATA_ROOT, "splits/val.csv", cache_file, device, seed=42)` | Run the validation videos through R3D-18. |
| 7 | `print(f"{len(bags)} videos, first one has features of shape {tuple(bags[0].features.shape)}")` | Print how many videos there are and the size of the first one's feature table: `(clips, 512)`. |

### 4.19 `notebooks/06_train.ipynb`

Train the last layer. Uses `src/train.py`.

#### Cell: can the loop learn?

```python
import torch
from torch import nn

from src import train
from src.mil import VideoBag

torch.manual_seed(42)
bags = [
    VideoBag(str(i), i % 2, torch.tensor([[float(2 * (i % 2) - 1)]]), [(0, 2)])
    for i in range(8)
]
head = nn.Linear(1, 2)
optimizer = torch.optim.AdamW(head.parameters(), lr=0.1, weight_decay=0)
losses = [train.train_epoch(head, bags, optimizer, 4, epoch, 1.0) for epoch in range(16)]
print(f"Loss went from {losses[0]:.3f} to {losses[-1]:.3f}")
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `import torch` | PyTorch. |
| 2 | `from torch import nn` | Layers. |
| 4 | `from src import train` | The whole training file, used as `train.something`. |
| 5 | `from src.mil import VideoBag` | The bag class. |
| 7 | `torch.manual_seed(42)` | Same result every run. |
| 8 | `bags = [` | Starts a list of made-up videos. |
| 9 | `VideoBag(str(i), i % 2, torch.tensor([[float(2 * (i % 2) - 1)]]), [(0, 2)])` | Labels alternate 0 and 1; the single feature is −1 for normal and +1 for theft. |
| 10 | `for i in range(8)` | Make 8. |
| 11 | `]` | Ends the list. |
| 12 | `head = nn.Linear(1, 2)` | A tiny layer. |
| 13 | `optimizer = torch.optim.AdamW(head.parameters(), lr=0.1, weight_decay=0)` | The optimizer, with a large learning rate. |
| 14 | `losses = [train.train_epoch(head, bags, optimizer, 4, epoch, 1.0) for epoch in range(16)]` | Train 16 epochs and keep every loss. |
| 15 | `print(f"Loss went from {losses[0]:.3f} to {losses[-1]:.3f}")` | The loss should become much smaller. |

#### Cell: real training (optional)

```python
RUN_REAL_TRAINING = False
MODEL = "r3d18"

if RUN_REAL_TRAINING:
    output = f"data/notebooks/mil-{MODEL}"
    sys.argv = ["train", "--data-root", str(DATA_ROOT), "--model", MODEL, "--output", output]
    train.main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `RUN_REAL_TRAINING = False` | Switched off until you have the dataset. |
| 2 | `MODEL = "r3d18"` | Choose the model. Use the same name in notebooks 06 and 07. |
| 4 | `if RUN_REAL_TRAINING:` | Runs only when switched on. |
| 5 | `output = f"data/notebooks/mil-{MODEL}"` | Set a separate notebook output folder for this model. |
| 6 | `sys.argv = ["train", "--data-root", str(DATA_ROOT), "--model", MODEL, "--output", output]` | Pass the data path, model and output folder as command-line settings. |
| 7 | `train.main()` | Run the normal training program. |

### 4.20 `notebooks/07_evaluate.ipynb`

Understand the metrics, then score a saved model. Uses `src/evaluate.py`.

#### Cell: metrics on three made-up videos

```python
import json

from src import evaluate

sample = [
    evaluate.Prediction("normal-a", 0, 0.2, 0, 2),
    evaluate.Prediction("normal-b", 0, 0.6, 2, 4),
    evaluate.Prediction("theft-a", 1, 0.8, 4, 6),
]
print(json.dumps(evaluate.video_metrics(sample, threshold=0.5), indent=2))
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `import json` | For printing dictionaries neatly. |
| 3 | `from src import evaluate` | The evaluation file. |
| 5 | `sample = [` | Starts the list. |
| 6 | `evaluate.Prediction("normal-a", 0, 0.2, 0, 2),` | A normal video with probability 0.2: not flagged, correct. |
| 7 | `evaluate.Prediction("normal-b", 0, 0.6, 2, 4),` | A normal video with 0.6: flagged, a false alarm. |
| 8 | `evaluate.Prediction("theft-a", 1, 0.8, 4, 6),` | A theft video with 0.8: flagged, correct. |
| 9 | `]` | Ends the list. |
| 10 | `print(json.dumps(evaluate.video_metrics(sample, threshold=0.5), indent=2))` | At threshold 0.5: precision 0.5 (1 of 2 flags was right) and recall 1.0 (the only theft was caught). |

#### Cell: score the saved model (optional)

```python
EVALUATE_SAVED_RUN = False
MODEL = "r3d18"

if EVALUATE_SAVED_RUN:
    output = f"data/notebooks/mil-{MODEL}"
    sys.argv = ["evaluate", "--data-root", str(DATA_ROOT), "--model", MODEL, "--output", output]
    evaluate.main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `EVALUATE_SAVED_RUN = False` | Switched off until notebook 06 has trained a model. |
| 2 | `MODEL = "r3d18"` | Choose the model. Use the same name in notebooks 06 and 07. |
| 4 | `if EVALUATE_SAVED_RUN:` | Runs only when switched on. |
| 5 | `output = f"data/notebooks/mil-{MODEL}"` | Set a separate notebook output folder for this model. |
| 6 | `sys.argv = ["evaluate", "--data-root", str(DATA_ROOT), "--model", MODEL, "--output", output]` | Pass the data path, model and output folder as command-line settings. |
| 7 | `evaluate.main()` | Run the normal evaluation program. |

### 4.21 `notebooks/08_tests.ipynb`

Run all the tests from a notebook.

#### Cell: run pytest

```python
import subprocess

result = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
print(result.stdout)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `import subprocess` | Runs another program. |
| 3 | `result = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)` | Starts pytest with the same Python as the notebook. `-q` means short output; `capture_output` collects what it prints. |
| 4 | `print(result.stdout)` | Shows the result. Look for `passed`. |

### 4.22 `src/finetune.py`

Stage 2 updates R3D-18 `layer4` and the head. Only the winning clip from each video keeps a gradient graph.

#### Imports and settings

```python
"""Fine-tune R3D-18 layer4 and its head on whole-video labels."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import read_split, video_clips
from .evaluate import validation_result, video_metrics, video_prediction, write_results
from .mil import clip_scores
from .model import build_model
from .train import check_no_leakage

SEED = 42
VIDEOS_PER_STEP = 8
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Fine-tune R3D-18 layer4 and its head on whole-video labels."""` | Docstring naming the layers and labels used in Stage 2. |
| 3 | `import argparse` | Read settings from the command line. |
| 4 | `import json` | Format the validation metrics as JSON. |
| 5 | `import random` | Shuffle rows in a repeatable order. |
| 6 | `from pathlib import Path` | Handle filesystem paths. |
| 8 | `import torch` | Import PyTorch tensors, neural networks and training tools. |
| 9 | `from torch.nn import functional as F` | Import loss functions. |
| 11 | `from .data import read_split, video_clips` | Borrow the split reader and the shared clip loader. |
| 12 | `from .evaluate import validation_result, video_metrics, video_prediction, write_results` | Reuse the existing validation rule, metrics, video prediction and report writer. |
| 13 | `from .mil import clip_scores` | Reuse the difference between the Shoplifting and Normal logits. |
| 14 | `from .model import build_model` | Build the pretrained R3D-18 model. |
| 15 | `from .train import check_no_leakage` | Reuse the check that prevents a source from appearing in both splits. |
| 17 | `SEED = 42` | Set the base random seed to the same value as Stage 1. |
| 18 | `VIDEOS_PER_STEP = 8` | Update the optimizer after accumulating gradients from eight source videos. |

#### Score clips in small batches

```python
@torch.no_grad()
def score_clips(model, clips, device):
    """Score two clips at a time without keeping their activations."""
    with torch.autocast(device, enabled=device == "cuda"):
        scores = [clip_scores(model, batch.to(device)).float().cpu() for batch in clips.split(2)]
    return torch.cat(scores)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 21 | `@torch.no_grad()` | Switch gradient tracking off for every call to `score_clips`. |
| 22 | `def score_clips(model, clips, device):` | Take the model, the CPU clip tensor and the target device name. |
| 23 | `"""Score two clips at a time without keeping their activations."""` | Docstring explaining the two-clip scoring batch. |
| 24 | `with torch.autocast(device, enabled=device == "cuda"):` | Enable mixed precision on CUDA. CPU calculations use their normal precision. |
| 25 | `scores = [clip_scores(model, batch.to(device)).float().cpu() for batch in clips.split(2)]` | Move two clips at a time to the model, score them and collect the results as floats on the CPU. |
| 26 | `return torch.cat(scores)` | Join the batches into one vector with a score for each clip. |

#### Train one epoch

```python
def train_epoch(model, rows, root, optimizer, scaler, device, seed):
    """Use the highest-scoring clip to calculate each video's training loss."""
    rows = rows.copy()
    random.Random(seed).shuffle(rows)
    torch.manual_seed(seed)
    positives = sum(row["label"] == "1" for row in rows)
    weight = torch.tensor((len(rows) - positives) / positives, device=device)
    total_loss = 0.0

    for first in range(0, len(rows), VIDEOS_PER_STEP):
        batch = rows[first:first + VIDEOS_PER_STEP]
        optimizer.zero_grad()
        for row in batch:
            clips, _ = video_clips(root / row["path"], training=True)
            index = score_clips(model, clips, device).argmax().item()
            clip = clips[index:index + 1].to(device)
            label = torch.tensor([float(row["label"])], device=device)
            with torch.autocast(device, enabled=device == "cuda"):
                score = clip_scores(model, clip)
                loss = F.binary_cross_entropy_with_logits(score, label, pos_weight=weight)
            scaler.scale(loss / len(batch)).backward()
            total_loss += loss.item()
        scaler.step(optimizer)
        scaler.update()
    return total_loss / len(rows)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 29 | `def train_epoch(model, rows, root, optimizer, scaler, device, seed):` | Train on the full set of source videos for one epoch. |
| 30 | `"""Use the highest-scoring clip to calculate each video's training loss."""` | Docstring summarizing max-pooling MIL training. |
| 31 | `rows = rows.copy()` | Copy the list so shuffling does not change the original split order. |
| 32 | `random.Random(seed).shuffle(rows)` | Shuffle in a repeatable order with this epoch’s seed. |
| 33 | `torch.manual_seed(seed)` | Set the seed for PyTorch’s random crops and flips. |
| 34 | `positives = sum(row["label"] == "1" for row in rows)` | Count Shoplifting source videos. |
| 35 | `weight = torch.tensor((len(rows) - positives) / positives, device=device)` | Weight positive loss by the ratio of Normal to Shoplifting sources. |
| 36 | `total_loss = 0.0` | Start the running loss at zero. |
| 38 | `for first in range(0, len(rows), VIDEOS_PER_STEP):` | Visit consecutive groups of eight shuffled source videos. |
| 39 | `batch = rows[first:first + VIDEOS_PER_STEP]` | Take the current group. The last group can have fewer than eight items. |
| 40 | `optimizer.zero_grad()` | Clear gradients before starting a new optimizer step. |
| 41 | `for row in batch:` | Process one source video at a time. |
| 42 | `clips, _ = video_clips(root / row["path"], training=True)` | Decode and augment its clips. `_` ignores the time ranges during training. |
| 43 | `index = score_clips(model, clips, device).argmax().item()` | Find the clip with the highest score, using the pass without gradients. |
| 44 | `clip = clips[index:index + 1].to(device)` | Move only the selected clip to the device. The slice keeps a batch dimension of one. |
| 45 | `label = torch.tensor([float(row["label"])], device=device)` | Make a one-element float tensor holding the source label. |
| 46 | `with torch.autocast(device, enabled=device == "cuda"):` | Use the same CUDA precision as in the first pass. |
| 47 | `score = clip_scores(model, clip)` | Run the selected clip again, this time keeping the graph needed for backpropagation. |
| 48 | `loss = F.binary_cross_entropy_with_logits(score, label, pos_weight=weight)` | Compare its pooled score with the video label, using the positive weight. |
| 49 | `scaler.scale(loss / len(batch)).backward()` | Divide by the number of source videos in the group and add this video’s gradients. CUDA loss scaling helps preserve small gradients. |
| 50 | `total_loss += loss.item()` | Add the unscaled loss to the total for reporting. |
| 51 | `scaler.step(optimizer)` | Update parameters once per group with the accumulated gradients. |
| 52 | `scaler.update()` | Update the CUDA loss scale. The scaler passes the normal CPU step through unchanged. |
| 53 | `return total_loss / len(rows)` | Report mean loss per video. |

#### Predict on a split

```python
def predict_split(model, rows, root, device):
    """Score each source and retain its highest-scoring window."""
    predictions = []
    for row in rows:
        clips, windows = video_clips(root / row["path"])
        scores = score_clips(model, clips, device)
        predictions.append(video_prediction(row["path"], int(row["label"]), scores, windows))
    return predictions
```

| Line | Code | What it does |
| ---: | --- | --- |
| 56 | `def predict_split(model, rows, root, device):` | Take the rows for a split and the model to evaluate. |
| 57 | `"""Score each source and retain its highest-scoring window."""` | Docstring describing the highest window saved with each prediction. |
| 58 | `predictions = []` | Start the list of predictions. |
| 59 | `for row in rows:` | Work through the split one video at a time. |
| 60 | `clips, windows = video_clips(root / row["path"])` | Decode each source with the default center crop and get the time ranges. |
| 61 | `scores = score_clips(model, clips, device)` | Score its windows without gradient tracking. |
| 62 | `predictions.append(video_prediction(row["path"], int(row["label"]), scores, windows))` | Store its label, max-pooled probability and the matching window. |
| 63 | `return predictions` | Return one prediction per video. |

#### Save and restore

```python
def save_checkpoint(path, state):
    """Replace the previous checkpoint only after the new one is written."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def restore_model(model, state):
    """Restore the two parts that changed during training."""
    model.layer4.load_state_dict(state["layer4"])
    model.fc.load_state_dict(state["head"])
```

| Line | Code | What it does |
| ---: | --- | --- |
| 66 | `def save_checkpoint(path, state):` | Take a target path and the checkpoint data. |
| 67 | `"""Replace the previous checkpoint only after the new one is written."""` | Docstring describing how replacement works. |
| 68 | `temporary = path.with_suffix(".tmp")` | Write beside the target in a file with a temporary suffix. |
| 69 | `torch.save(state, temporary)` | Save the tensors and metadata to that file. |
| 70 | `temporary.replace(path)` | Replace the old target after the write is complete. |
| 73 | `def restore_model(model, state):` | Take the model and a saved Stage 2 checkpoint. |
| 74 | `"""Restore the two parts that changed during training."""` | Docstring identifying which weights need restoring. |
| 75 | `model.layer4.load_state_dict(state["layer4"])` | Restore `layer4` weights and its stored normalization statistics. |
| 76 | `model.fc.load_state_dict(state["head"])` | Restore the two-class head. |

#### Set up a new or resumed run

```python
def fit(model, train_rows, val_rows, args, device):
    """Train layer4 and the head, or resume from the last completed epoch."""
    model.to(device).eval()  # both passes use the same stored BatchNorm statistics
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW([
        {"params": model.layer4.parameters(), "lr": 1e-4},
        {"params": model.fc.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "latest.pt"
    best = args.output / "best.pt"
    start, best_epoch = 1, 0
    best_rank = (-1.0, float("-inf"))
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        restore_model(model, state)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start = state["epoch"] + 1
        best_rank, best_epoch = state["best_rank"], state["best_epoch"]
    else:
        stage1 = torch.load(args.stage1, map_location="cpu", weights_only=True)
        model.fc.load_state_dict(stage1["head"])
```

| Line | Code | What it does |
| ---: | --- | --- |
| 79 | `def fit(model, train_rows, val_rows, args, device):` | Fit or resume the model using the train and validation lists. |
| 80 | `"""Train layer4 and the head, or resume from the last completed epoch."""` | Docstring naming the two trainable parts. |
| 81 | `model.to(device).eval()  # both passes use the same stored BatchNorm statistics` | Move to the chosen device and use evaluation mode even during training. BatchNorm uses the same stored statistics in both passes. |
| 82 | `for parameter in model.layer4.parameters():` | Visit only the parameters in `layer4`. |
| 83 | `parameter.requires_grad = True` | Allow gradients for these parameters. The head was already trainable. |
| 84 | `optimizer = torch.optim.AdamW([` | Start AdamW with two parameter groups. |
| 85 | `{"params": model.layer4.parameters(), "lr": 1e-4},` | Give `layer4` the smaller learning rate of 0.0001. |
| 86 | `{"params": model.fc.parameters(), "lr": 1e-3},` | Give the head the learning rate of 0.001. |
| 87 | `], weight_decay=1e-4)` | Apply weight decay to both groups. |
| 88 | `scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")` | Use gradient scaling when training on CUDA. |
| 90 | `args.output.mkdir(parents=True, exist_ok=True)` | Create the output folder if needed. |
| 91 | `latest = args.output / "latest.pt"` | `latest.pt` holds the resume state. |
| 92 | `best = args.output / "best.pt"` | `best.pt` holds the selected weights and validation threshold. |
| 93 | `start, best_epoch = 1, 0` | Start at epoch one with no selected epoch yet. |
| 94 | `best_rank = (-1.0, float("-inf"))` | Initialize the best pair so the first epoch can replace it. |
| 95 | `if args.resume:` | Choose the resume path when requested. |
| 96 | `state = torch.load(latest, map_location="cpu", weights_only=True)` | Read the latest checkpoint on the CPU. |
| 97 | `restore_model(model, state)` | Restore the fine-tuned weights. |
| 98 | `optimizer.load_state_dict(state["optimizer"])` | Restore AdamW’s stored updates and step counters. |
| 99 | `scaler.load_state_dict(state["scaler"])` | Restore the mixed-precision scale. |
| 100 | `start = state["epoch"] + 1` | Start at the epoch after the saved one. |
| 101 | `best_rank, best_epoch = state["best_rank"], state["best_epoch"]` | Restore the best validation rank and its epoch for early stopping. |
| 102 | `else:` | On a fresh run, start from Stage 1. |
| 103 | `stage1 = torch.load(args.stage1, map_location="cpu", weights_only=True)` | Read the frozen model’s selected head checkpoint. |
| 104 | `model.fc.load_state_dict(stage1["head"])` | Copy the trained head into R3D-18. The backbone still has its pretrained weights. |

#### Train and select the best checkpoint

```python
    for epoch in range(start, args.epochs + 1):
        print(f"Starting stage 2 epoch {epoch} on {device}", flush=True)
        loss = train_epoch(model, train_rows, args.data_root, optimizer, scaler, device, SEED + epoch)
        predictions = predict_split(model, val_rows, args.data_root, device)
        metrics, val_loss = validation_result(predictions)
        rank = (metrics["f1"], -val_loss)
        state = {"layer4": model.layer4.state_dict(), "head": model.fc.state_dict(),
                 "epoch": epoch, "threshold": metrics["threshold"]}
        if rank > best_rank:
            best_rank, best_epoch = rank, epoch
            save_checkpoint(best, state)
            write_results(args.output, predictions, metrics)
        save_checkpoint(latest, {**state, "optimizer": optimizer.state_dict(),
                                 "scaler": scaler.state_dict(), "best_rank": best_rank,
                                 "best_epoch": best_epoch})
        print(f"epoch {epoch:02d}  train_loss={loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_f1={metrics['f1']:.4f}  threshold={metrics['threshold']:.4f}", flush=True)
        if epoch - best_epoch >= 8:
            break

    state = torch.load(best, map_location="cpu", weights_only=True)
    restore_model(model, state)
    predictions = predict_split(model, val_rows, args.data_root, device)
    metrics = video_metrics(predictions, state["threshold"])
    write_results(args.output, predictions, metrics)
    print(f"Best epoch: {state['epoch']}")
    print(json.dumps(metrics, indent=2))
```

| Line | Code | What it does |
| ---: | --- | --- |
| 106 | `for epoch in range(start, args.epochs + 1):` | Loop up to the requested total number of epochs. |
| 107 | `print(f"Starting stage 2 epoch {epoch} on {device}", flush=True)` | Report the epoch before it starts. `flush=True` shows progress without waiting for the output buffer. |
| 108 | `loss = train_epoch(model, train_rows, args.data_root, optimizer, scaler, device, SEED + epoch)` | Train for one epoch with its own repeatable seed. |
| 109 | `predictions = predict_split(model, val_rows, args.data_root, device)` | Score the validation videos with fixed center crops. |
| 110 | `metrics, val_loss = validation_result(predictions)` | Choose the validation threshold and compute the metrics and loss. |
| 111 | `rank = (metrics["f1"], -val_loss)` | Rank by higher F1, then lower validation loss when F1 ties. |
| 112 | `state = {"layer4": model.layer4.state_dict(), "head": model.fc.state_dict(),` | Keep the two model parts Stage 2 changes. |
| 113 | `"epoch": epoch, "threshold": metrics["threshold"]}` | Include the epoch and its selected threshold. |
| 114 | `if rank > best_rank:` | Save a new best model when the validation rank improves. |
| 115 | `best_rank, best_epoch = rank, epoch` | Remember the best rank and epoch. |
| 116 | `save_checkpoint(best, state)` | Save the model and threshold for this best epoch. |
| 117 | `write_results(args.output, predictions, metrics)` | Save its validation metrics and video windows. |
| 118 | `save_checkpoint(latest, {**state, "optimizer": optimizer.state_dict(),` | Save the latest model plus the optimizer state needed to resume. |
| 119 | `"scaler": scaler.state_dict(), "best_rank": best_rank,` | Keep the gradient scaler and best validation rank. |
| 120 | `"best_epoch": best_epoch})` | Keep the best epoch so the patience limit survives a restart. |
| 121 | `print(f"epoch {epoch:02d}  train_loss={loss:.4f}  val_loss={val_loss:.4f}  "` | Print the epoch and the mean train and validation losses. |
| 122 | `f"val_f1={metrics['f1']:.4f}  threshold={metrics['threshold']:.4f}", flush=True)` | Print its F1 and threshold. |
| 123 | `if epoch - best_epoch >= 8:` | Check whether eight epochs passed since the best result. |
| 124 | `break` | Stop early if validation has stopped improving. |
| 126 | `state = torch.load(best, map_location="cpu", weights_only=True)` | Read the best checkpoint at the end of training. |
| 127 | `restore_model(model, state)` | Restore its weights. |
| 128 | `predictions = predict_split(model, val_rows, args.data_root, device)` | Score the validation videos with those weights. |
| 129 | `metrics = video_metrics(predictions, state["threshold"])` | Use the saved threshold to calculate the final validation metrics. |
| 130 | `write_results(args.output, predictions, metrics)` | Save the report for the best epoch. |
| 131 | `print(f"Best epoch: {state['epoch']}")` | Print which epoch was selected. |
| 132 | `print(json.dumps(metrics, indent=2))` | Print the metrics as JSON. |

#### Run from the command line

```python
def main():
    """Start Stage 2 on the fixed train and validation splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--stage1", type=Path, default=Path("data/mil-r3d18/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("data/mil-r3d18-stage2"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = Path("splits/train.csv"), Path("splits/val.csv")
    check_no_leakage(train, val)
    fit(build_model(), read_split(train), read_split(val), args, device)


if __name__ == "__main__":
    main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 135 | `def main():` | Start the command-line entry point. |
| 136 | `"""Start Stage 2 on the fixed train and validation splits."""` | Docstring explaining which splits it uses. |
| 137 | `parser = argparse.ArgumentParser(description=__doc__)` | Build the option parser using the file description. |
| 138 | `parser.add_argument("--data-root", type=Path, default=Path("data"))` | Take the folder containing the relative video paths. |
| 139 | `parser.add_argument("--stage1", type=Path, default=Path("data/mil-r3d18/best.pt"))` | Take the path to the Stage 1 head. |
| 140 | `parser.add_argument("--output", type=Path, default=Path("data/mil-r3d18-stage2"))` | Choose where to save the separate Stage 2 outputs. |
| 141 | `parser.add_argument("--epochs", type=int, default=12)` | Set the total epoch limit, including any completed epochs on resume. |
| 142 | `parser.add_argument("--resume", action="store_true")` | Turn on resuming when the flag is present. |
| 143 | `args = parser.parse_args()` | Read the parsed options. |
| 144 | `device = "cuda" if torch.cuda.is_available() else "cpu"` | Use CUDA when available, otherwise use the CPU. |
| 145 | `train, val = Path("splits/train.csv"), Path("splits/val.csv")` | Point to the fixed train and validation splits. |
| 146 | `check_no_leakage(train, val)` | Check that their paths and groups are disjoint. |
| 147 | `fit(build_model(), read_split(train), read_split(val), args, device)` | Build R3D-18, read the two splits and start fitting. |
| 150 | `if __name__ == "__main__":` | True when Python runs this file as a module instead of importing it. |
| 151 | `main()` | Run the command-line entry point. |

### 4.23 `notebooks/09_finetune_kaggle.ipynb`

Clone the private repo and run Stage 2 with the private inputs.

#### Cell: Settings

```python
RUN_STAGE2 = False
RESUME = False
EPOCHS = 12
BRANCH = "main"
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `RUN_STAGE2 = False` | Keep slow work off until the inputs and GPU are available. |
| 2 | `RESUME = False` | Start a new run by default. Set this to `True` to resume. |
| 3 | `EPOCHS = 12` | Limit the run to 12 total epochs. |
| 4 | `BRANCH = "main"` | Clone the `main` branch. |

#### Cell: Code and dataset

```python
if RUN_STAGE2:
    import os
    import subprocess
    import sys
    from base64 import b64encode
    from pathlib import Path
    from zipfile import ZipFile

    from kaggle_secrets import UserSecretsClient

    repo = Path("/tmp/ShopliftingProject")
    if not repo.is_dir():
        token = UserSecretsClient().get_secret("GITHUB_TOKEN")
        auth = b64encode(f"x-access-token:{token}".encode()).decode()
        env = dict(os.environ, GIT_CONFIG_COUNT="1",
                   GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                   GIT_CONFIG_VALUE_0=f"Authorization: Basic {auth}")
        url = "https://github.com/MohamedElghali1/ShopliftingProject.git"
        subprocess.run(["git", "clone", "--branch", BRANCH, url, str(repo)], env=env, check=True)

    inputs = Path("/kaggle/input")
    dataset = next((p for p in inputs.rglob("Dataset") if (p / "Normal").is_dir()), None)
    data_root = dataset.parent if dataset else Path("/tmp/mnnit")
    if not (data_root / "Dataset").is_dir():
        with ZipFile(next(inputs.rglob("Dataset.zip"))) as archive:
            archive.extractall(data_root)
    stage1 = next(inputs.rglob("stage1.pt"))
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `if RUN_STAGE2:` | Run setup only when training is enabled. |
| 2 | `import os` | Import the environment and working-folder functions. |
| 3 | `import subprocess` | Import the function that can run Git. |
| 4 | `import sys` | Import Python’s path and argument settings for the training cell. |
| 5 | `from base64 import b64encode` | Import the encoder for Git’s HTTP authentication header. |
| 6 | `from pathlib import Path` | Import filesystem paths. |
| 7 | `from zipfile import ZipFile` | Import the ZIP reader for the original dataset archive. |
| 9 | `from kaggle_secrets import UserSecretsClient` | Import the Kaggle helper that reads a secret granted to this notebook. |
| 11 | `repo = Path("/tmp/ShopliftingProject")` | Put the cloned source in temporary storage. |
| 12 | `if not repo.is_dir():` | Clone only if the folder does not already exist in the session. |
| 13 | `token = UserSecretsClient().get_secret("GITHUB_TOKEN")` | Read the repository credential from Kaggle Secrets. |
| 14 | `auth = b64encode(f"x-access-token:{token}".encode()).decode()` | Put the credential in the encoding GitHub expects for HTTP Basic authentication. |
| 15 | `env = dict(os.environ, GIT_CONFIG_COUNT="1",` | Copy the environment and add one temporary Git configuration entry. |
| 16 | `GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",` | Set that entry to send an authentication header only to GitHub. |
| 17 | `GIT_CONFIG_VALUE_0=f"Authorization: Basic {auth}")` | Supply the header in the child process environment, keeping it out of the URL and notebook source. |
| 18 | `url = "https://github.com/MohamedElghali1/ShopliftingProject.git"` | Set the normal GitHub HTTPS URL. |
| 19 | `subprocess.run(["git", "clone", "--branch", BRANCH, url, str(repo)], env=env, check=True)` | Clone the chosen branch. `check=True` stops this cell if the clone fails. |
| 21 | `inputs = Path("/kaggle/input")` | Locate Kaggle’s attached inputs. |
| 22 | `dataset = next((p for p in inputs.rglob("Dataset") if (p / "Normal").is_dir()), None)` | Search for the extracted `Dataset` directory by looking for its Normal folder. |
| 23 | `data_root = dataset.parent if dataset else Path("/tmp/mnnit")` | Use the parent of an extracted dataset or a temporary extraction folder. |
| 24 | `if not (data_root / "Dataset").is_dir():` | Extract only if the video directory is still missing. |
| 25 | `with ZipFile(next(inputs.rglob("Dataset.zip"))) as archive:` | Open the original archive from the private input. |
| 26 | `archive.extractall(data_root)` | Extract the dataset into the temporary folder. |
| 27 | `stage1 = next(inputs.rglob("stage1.pt"))` | Locate the Stage 1 checkpoint by filename in the attached inputs. |

#### Cell: Train or resume

```python
if RUN_STAGE2:
    from shutil import copyfile

    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from src.finetune import main

    output = Path("/kaggle/working/stage2")
    if RESUME and not (output / "latest.pt").is_file():
        previous = next(inputs.rglob("latest.pt")).parent
        output.mkdir(parents=True, exist_ok=True)
        for name in ("best.pt", "latest.pt"):
            copyfile(previous / name, output / name)

    sys.argv = ["finetune", "--data-root", str(data_root), "--stage1", str(stage1),
                "--output", str(output), "--epochs", str(EPOCHS)]
    if RESUME:
        sys.argv.append("--resume")
    main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `if RUN_STAGE2:` | Run Stage 2 only when enabled. |
| 2 | `from shutil import copyfile` | Import the function that copies checkpoints from the read-only input. |
| 4 | `os.chdir(repo)` | Move to the checkout so the split paths are available. |
| 5 | `sys.path.insert(0, str(repo))` | Allow Python to import `src` from the checkout. |
| 6 | `from src.finetune import main` | Import the project’s usual Stage 2 entry point. |
| 8 | `output = Path("/kaggle/working/stage2")` | Put checkpoints and reports in the outputs Kaggle saves. |
| 9 | `if RESUME and not (output / "latest.pt").is_file():` | Restore prior outputs only when resuming and the current session has no latest checkpoint. |
| 10 | `previous = next(inputs.rglob("latest.pt")).parent` | Locate the attached previous output by its latest checkpoint. |
| 11 | `output.mkdir(parents=True, exist_ok=True)` | Create the current output folder. |
| 12 | `for name in ("best.pt", "latest.pt"):` | Copy both the selected model and the latest resume state. |
| 13 | `copyfile(previous / name, output / name)` | Copy each file from the previous output into the current working directory. |
| 15 | `sys.argv = ["finetune", "--data-root", str(data_root), "--stage1", str(stage1),` | Pass the mounted dataset and Stage 1 paths to the normal CLI. |
| 16 | `"--output", str(output), "--epochs", str(EPOCHS)]` | Set the output path and total epoch limit. |
| 17 | `if RESUME:` | Enable the resume flag when requested. |
| 18 | `sys.argv.append("--resume")` | Add the `--resume` option to these arguments. |
| 19 | `main()` | Run the project’s normal Stage 2 training code. |

### 4.24 `src/errors.py`

Phase 7: lists the validation mistakes and draws the charts.

```python
"""Show which validation videos the model got wrong, with figures."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # draw into files, without opening a window
import matplotlib.pyplot as plt
import numpy as np

from .data import read_frames


def read_results(results):
    """Read the rows and metrics saved by training or evaluation."""
    with open(results / "validation_windows.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    metrics = json.loads((results / "validation_metrics.json").read_text())
    return rows, metrics


def find_errors(rows):
    """Split the wrong rows into false alarms and missed thefts."""
    false_alarms = [r for r in rows if r["label"] == "0" and r["predicted_label"] == "1"]
    missed = [r for r in rows if r["label"] == "1" and r["predicted_label"] == "0"]
    return false_alarms, missed


def plot_scores(rows, threshold, path):
    """Draw every video's probability, split by its true label."""
    plt.figure(figsize=(7, 3))
    for label, name in (("0", "Normal"), ("1", "Shoplifting")):
        values = [float(r["probability"]) for r in rows if r["label"] == label]
        plt.scatter(values, [name] * len(values), alpha=0.7)
    plt.axvline(threshold, color="black", linestyle="--", label=f"threshold {threshold:.3f}")
    plt.xlabel("predicted probability of shoplifting")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(matrix, path):
    """Draw the 2 x 2 table of true labels against predicted labels."""
    names = ["Normal", "Shoplifting"]
    plt.figure(figsize=(4, 3.5))
    plt.imshow(matrix, cmap="Blues", vmin=0)
    for row in range(2):
        for column in range(2):
            color = "white" if matrix[row][column] > np.max(matrix) / 2 else "black"
            plt.text(column, row, matrix[row][column], ha="center", va="center", color=color)
    plt.xticks([0, 1], names)
    plt.yticks([0, 1], names)
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_frames(row, data_root, path):
    """Save eight frames from the window that decided this video's score."""
    video = data_root / row["path"]
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    start = round(float(row["start_seconds"]) * fps)
    end = round(float(row["end_seconds"]) * fps)
    frames = read_frames(video, start, end)[::2]  # every second frame of the 16
    sheet = np.vstack([np.hstack(frames[:4]), np.hstack(frames[4:])])
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def main():
    """Print the mistakes and save the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("data/mil-r3d18"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows, metrics = read_results(args.results)
    plot_scores(rows, metrics["threshold"], args.output / "scores.png")
    plot_confusion(metrics["confusion_matrix"], args.output / "confusion.png")

    for name, errors in zip(("false_alarm", "missed"), find_errors(rows)):
        print(f"{name}: {len(errors)}")
        for number, row in enumerate(errors, start=1):
            print(f"  {number}. {row['path']}  probability={float(row['probability']):.4f}  "
                  f"window={float(row['start_seconds']):.1f}-{float(row['end_seconds']):.1f} s")
            save_frames(row, args.data_root, args.output / f"{name}_{number}.png")


if __name__ == "__main__":
    main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Show which validation videos the model got wrong, with figures."""` | Docstring saying what the script does. |
| 3 | `import argparse` | Read the command-line options. |
| 4 | `import csv` | Read the saved CSV file. |
| 5 | `import json` | Read the saved JSON metrics. |
| 6 | `from pathlib import Path` | Import paths. |
| 8 | `import cv2` | OpenCV reads videos and writes pictures. |
| 9 | `import matplotlib` | The charting library. |
| 11 | `matplotlib.use("Agg")  # draw into files, without opening a window` | Draw to files only, so no window is needed. |
| 12 | `import matplotlib.pyplot as plt` | The plotting functions, imported after the drawing mode is chosen. |
| 13 | `import numpy as np` | NumPy joins frames into one picture. |
| 15 | `from .data import read_frames` | The project's function that reads 16 frames from a window. |
| 18 | `def read_results(results):` | Define the reader for a results folder. |
| 19 | `"""Read the rows and metrics saved by training or evaluation."""` | Docstring. |
| 20 | `with open(results / "validation_windows.csv", newline="", encoding="utf-8") as file:` | Open the one-row-per-video table. |
| 21 | `rows = list(csv.DictReader(file))` | Turn each row into a dictionary. |
| 22 | `metrics = json.loads((results / "validation_metrics.json").read_text())` | Parse the metrics, including the threshold. |
| 23 | `return rows, metrics` | Give both back. |
| 26 | `def find_errors(rows):` | Define the function that picks out mistakes. |
| 27 | `"""Split the wrong rows into false alarms and missed thefts."""` | Docstring. |
| 28 | `false_alarms = [r for r in rows if r["label"] == "0" and r["predicted_label"] == "1"]` | A false alarm: a Normal video that was flagged. |
| 29 | `missed = [r for r in rows if r["label"] == "1" and r["predicted_label"] == "0"]` | A miss: a Shoplifting video that was not flagged. |
| 30 | `return false_alarms, missed` | Return the two lists. |
| 33 | `def plot_scores(rows, threshold, path):` | Define the score chart. |
| 34 | `"""Draw every video's probability, split by its true label."""` | Docstring. |
| 35 | `plt.figure(figsize=(7, 3))` | Start a wide, short figure. |
| 36 | `for label, name in (("0", "Normal"), ("1", "Shoplifting")):` | Do the same for each true label, with a readable name. |
| 37 | `values = [float(r["probability"]) for r in rows if r["label"] == label]` | Collect the probabilities of videos with that label. |
| 38 | `plt.scatter(values, [name] * len(values), alpha=0.7)` | Draw them as dots on one horizontal row. |
| 39 | `plt.axvline(threshold, color="black", linestyle="--", label=f"threshold {threshold:.3f}")` | Draw the threshold as a dashed vertical line. |
| 40 | `plt.xlabel("predicted probability of shoplifting")` | Label the horizontal axis. |
| 41 | `plt.legend()` | Show the legend. |
| 42 | `plt.tight_layout()` | Fit everything inside the picture. |
| 43 | `plt.savefig(path, dpi=150)` | Save the picture. |
| 44 | `plt.close()` | Close the figure to free memory. |
| 47 | `def plot_confusion(matrix, path):` | Define the confusion-matrix chart. |
| 48 | `"""Draw the 2 x 2 table of true labels against predicted labels."""` | Docstring. |
| 49 | `names = ["Normal", "Shoplifting"]` | Class names in label order. |
| 50 | `plt.figure(figsize=(4, 3.5))` | Start a small figure. |
| 51 | `plt.imshow(matrix, cmap="Blues", vmin=0)` | Colour each cell by its count. |
| 52 | `for row in range(2):` | Go through both true labels. |
| 53 | `for column in range(2):` | Go through both predicted labels. |
| 54 | `color = "white" if matrix[row][column] > np.max(matrix) / 2 else "black"` | Use white text on dark cells and black on light ones. |
| 55 | `plt.text(column, row, matrix[row][column], ha="center", va="center", color=color)` | Write the count in the middle of the cell. |
| 56 | `plt.xticks([0, 1], names)` | Name the columns. |
| 57 | `plt.yticks([0, 1], names)` | Name the rows. |
| 58 | `plt.xlabel("predicted")` | Say that columns are predictions. |
| 59 | `plt.ylabel("true")` | Say that rows are true labels. |
| 60 | `plt.tight_layout()` | Fit everything inside the picture. |
| 61 | `plt.savefig(path, dpi=150)` | Save the picture. |
| 62 | `plt.close()` | Close the figure. |
| 65 | `def save_frames(row, data_root, path):` | Define the function that saves the frames behind one mistake. |
| 66 | `"""Save eight frames from the window that decided this video's score."""` | Docstring. |
| 67 | `video = data_root / row["path"]` | Full path of the video. |
| 68 | `capture = cv2.VideoCapture(str(video))` | Open it to ask for its frame rate. |
| 69 | `fps = capture.get(cv2.CAP_PROP_FPS)` | Frames per second. |
| 70 | `capture.release()` | Close it. |
| 71 | `start = round(float(row["start_seconds"]) * fps)` | Turn the window's start from seconds into a frame number. |
| 72 | `end = round(float(row["end_seconds"]) * fps)` | Do the same for the end. |
| 73 | `frames = read_frames(video, start, end)[::2]  # every second frame of the 16` | Read the 16 frames and keep every second one. |
| 74 | `sheet = np.vstack([np.hstack(frames[:4]), np.hstack(frames[4:])])` | Put four frames side by side, twice, and stack the two rows. |
| 75 | `cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))` | Save it, converting RGB back to OpenCV's BGR order. |
| 78 | `def main():` | Define the program's main function. |
| 79 | `"""Print the mistakes and save the figures."""` | Docstring. |
| 80 | `parser = argparse.ArgumentParser(description=__doc__)` | Set up option reading. |
| 81 | `parser.add_argument("--results", type=Path, default=Path("data/mil-r3d18"))` | Which results folder to study. |
| 82 | `parser.add_argument("--data-root", type=Path, default=Path("data"))` | Where the videos are. |
| 83 | `parser.add_argument("--output", type=Path, default=Path("data/figures"))` | Where to put the pictures. `data/` is never committed, because frames show people. |
| 84 | `args = parser.parse_args()` | Read the options. |
| 85 | `args.output.mkdir(parents=True, exist_ok=True)` | Create the output folder. |
| 87 | `rows, metrics = read_results(args.results)` | Load the rows and metrics. |
| 88 | `plot_scores(rows, metrics["threshold"], args.output / "scores.png")` | Save the score chart. |
| 89 | `plot_confusion(metrics["confusion_matrix"], args.output / "confusion.png")` | Save the confusion matrix chart. |
| 91 | `for name, errors in zip(("false_alarm", "missed"), find_errors(rows)):` | Handle false alarms first, then misses. |
| 92 | `print(f"{name}: {len(errors)}")` | Print how many there are. |
| 93 | `for number, row in enumerate(errors, start=1):` | Number each mistake from 1. |
| 94 | `print(f"  {number}. {row['path']}  probability={float(row['probability']):.4f}  "` | Print the video and its probability. |
| 95 | `f"window={float(row['start_seconds']):.1f}-{float(row['end_seconds']):.1f} s")` | Print the time window that decided the score (second half of the same print). |
| 96 | `save_frames(row, args.data_root, args.output / f"{name}_{number}.png")` | Save that window's frames. |
| 99 | `if __name__ == "__main__":` | Run `main` only when this file is run as a program. |
| 100 | `main()` | Start it. |

### 4.25 `src/gradcam.py`

Phase 7: Grad-CAM, a heat map of what pushed a clip toward shoplifting.

```python
"""Grad-CAM: show which parts of a clip pushed the score toward shoplifting."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .data import CROP_SIZE, RESIZE_HEIGHT, RESIZE_WIDTH, clip_windows, preprocess_clip, read_frames
from .model import load_trained_model


def grad_cam(model, clip):
    """Return a heat map (frames, height, width) with values from 0 to 1."""
    saved = []
    hook = model.layer4.register_forward_hook(lambda module, inputs, output: saved.append(output))
    batch = clip.unsqueeze(0).requires_grad_(True)  # the frozen layers need a gradient path
    outputs = model(batch)
    hook.remove()
    features = saved[0]  # (1, channels, time, height, width)
    gradients = torch.autograd.grad(outputs[0, 1] - outputs[0, 0], features)[0]
    weights = gradients.mean(dim=(2, 3, 4), keepdim=True)  # how much each channel matters
    heat = F.relu((weights * features).sum(dim=1, keepdim=True))
    heat = F.interpolate(heat, size=clip.shape[1:], mode="trilinear", align_corners=False)
    heat = heat[0, 0].detach().cpu()
    return heat / heat.max() if heat.max() > 0 else heat


def overlay(frames, heat):
    """Put eight frames on the top row and the same frames with heat below."""
    top = (RESIZE_HEIGHT - CROP_SIZE) // 2
    left = (RESIZE_WIDTH - CROP_SIZE) // 2
    frames = frames[:, top:top + CROP_SIZE, left:left + CROP_SIZE]  # what the model saw
    plain, colored = [], []
    for index in range(0, len(frames), 2):
        image = cv2.cvtColor(frames[index], cv2.COLOR_RGB2BGR)
        colors = cv2.applyColorMap(np.uint8(255 * heat[index].numpy()), cv2.COLORMAP_JET)
        plain.append(image)
        colored.append(cv2.addWeighted(image, 0.6, colors, 0.4, 0))
    return np.vstack([np.hstack(plain), np.hstack(colored)])


def best_window(model, path, device):
    """Return the frames, input and probability of the most suspicious window."""
    fps, windows = clip_windows(path)
    best = None
    for start, end in windows:
        frames = read_frames(path, start, end)
        clip = preprocess_clip(frames).to(device)
        with torch.no_grad():
            outputs = model(clip.unsqueeze(0))
        probability = (outputs[0, 1] - outputs[0, 0]).sigmoid().item()
        if best is None or probability > best[2]:
            best = frames, clip, probability, start / fps, end / fps
    return best


def main():
    """Save one Grad-CAM picture for each video given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--checkpoint", type=Path, default=Path("data/mil-r3d18/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("data/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_trained_model(args.checkpoint, device)
    for video in args.videos:
        frames, clip, probability, start, end = best_window(model, video, device)
        path = args.output / f"gradcam_{video.stem}.png"
        cv2.imwrite(str(path), overlay(frames, grad_cam(model, clip)))
        print(f"{video.name}: probability={probability:.4f} at {start:.1f}-{end:.1f} s -> {path}")


if __name__ == "__main__":
    main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Grad-CAM: show which parts of a clip pushed the score toward shoplifting."""` | Docstring. |
| 3 | `import argparse` | Read command-line options. |
| 4 | `from pathlib import Path` | Import paths. |
| 6 | `import cv2` | OpenCV colours and saves pictures. |
| 7 | `import numpy as np` | Array functions. |
| 8 | `import torch` | PyTorch. |
| 9 | `from torch.nn import functional as F` | `F` holds functions such as ReLU and resizing. |
| 11 | `from .data import CROP_SIZE, RESIZE_HEIGHT, RESIZE_WIDTH, clip_windows, preprocess_clip, read_frames` | Sizes and video-reading functions from `data.py`. |
| 12 | `from .model import load_trained_model` | The loader for a trained checkpoint. |
| 15 | `def grad_cam(model, clip):` | Define Grad-CAM for one clip of shape `(3, 16, 112, 112)`. |
| 16 | `"""Return a heat map (frames, height, width) with values from 0 to 1."""` | Docstring. |
| 17 | `saved = []` | A list that will receive the output of `layer4`. |
| 18 | `hook = model.layer4.register_forward_hook(lambda module, inputs, output: saved.append(output))` | A *hook* is a function PyTorch calls after `layer4` runs. It stores that output. |
| 19 | `batch = clip.unsqueeze(0).requires_grad_(True)  # the frozen layers need a gradient path` | Add the batch dimension and ask for gradients, which the frozen layers would otherwise not track. |
| 20 | `outputs = model(batch)` | Run the model once. |
| 21 | `hook.remove()` | Remove the hook. |
| 22 | `features = saved[0]  # (1, channels, time, height, width)` | `layer4` features: 512 channels over 2 time steps of 7 x 7. |
| 23 | `gradients = torch.autograd.grad(outputs[0, 1] - outputs[0, 0], features)[0]` | How much would each feature change the score (shoplifting minus normal)? |
| 24 | `weights = gradients.mean(dim=(2, 3, 4), keepdim=True)  # how much each channel matters` | Average each channel's gradient: one importance weight per channel. |
| 25 | `heat = F.relu((weights * features).sum(dim=1, keepdim=True))` | Weighted sum of the channels. ReLU keeps only what pushes toward shoplifting. |
| 26 | `heat = F.interpolate(heat, size=clip.shape[1:], mode="trilinear", align_corners=False)` | Stretch the small map up to 16 frames of 112 x 112. It only has 2 real time steps. |
| 27 | `heat = heat[0, 0].detach().cpu()` | Drop the two size-1 dimensions and move to the CPU. |
| 28 | `return heat / heat.max() if heat.max() > 0 else heat` | Scale to 0-1, unless the map is all zeros. |
| 31 | `def overlay(frames, heat):` | Define the picture builder. |
| 32 | `"""Put eight frames on the top row and the same frames with heat below."""` | Docstring. |
| 33 | `top = (RESIZE_HEIGHT - CROP_SIZE) // 2` | Vertical start of the centre crop. |
| 34 | `left = (RESIZE_WIDTH - CROP_SIZE) // 2` | Horizontal start of the centre crop. |
| 35 | `frames = frames[:, top:top + CROP_SIZE, left:left + CROP_SIZE]  # what the model saw` | Cut out the same area the model saw. |
| 36 | `plain, colored = [], []` | One list per row of the picture. |
| 37 | `for index in range(0, len(frames), 2):` | Take every second frame. |
| 38 | `image = cv2.cvtColor(frames[index], cv2.COLOR_RGB2BGR)` | Convert to OpenCV's colour order. |
| 39 | `colors = cv2.applyColorMap(np.uint8(255 * heat[index].numpy()), cv2.COLORMAP_JET)` | Turn the heat values into colours, red for high. |
| 40 | `plain.append(image)` | Keep the original for the top row. |
| 41 | `colored.append(cv2.addWeighted(image, 0.6, colors, 0.4, 0))` | Blend 60% picture with 40% colour for the bottom row. |
| 42 | `return np.vstack([np.hstack(plain), np.hstack(colored)])` | Join each row, then stack them. |
| 45 | `def best_window(model, path, device):` | Define the search for the window that decides the video's score. |
| 46 | `"""Return the frames, input and probability of the most suspicious window."""` | Docstring. |
| 47 | `fps, windows = clip_windows(path)` | Frame rate and the same windows used in training and evaluation. |
| 48 | `best = None` | Nothing found yet. |
| 49 | `for start, end in windows:` | Try each window. |
| 50 | `frames = read_frames(path, start, end)` | Read its 16 frames. |
| 51 | `clip = preprocess_clip(frames).to(device)` | Preprocess without random changes. |
| 52 | `with torch.no_grad():` | No gradients are needed while searching. |
| 53 | `outputs = model(clip.unsqueeze(0))` | Get the two output scores. |
| 54 | `probability = (outputs[0, 1] - outputs[0, 0]).sigmoid().item()` | Turn their difference into a probability. |
| 55 | `if best is None or probability > best[2]:` | Is this the highest so far? |
| 56 | `best = frames, clip, probability, start / fps, end / fps` | Remember it with its times in seconds. |
| 57 | `return best` | Return the winner. |
| 60 | `def main():` | Define the program's main function. |
| 61 | `"""Save one Grad-CAM picture for each video given."""` | Docstring. |
| 62 | `parser = argparse.ArgumentParser(description=__doc__)` | Set up option reading. |
| 63 | `parser.add_argument("videos", type=Path, nargs="+")` | One or more videos. |
| 64 | `parser.add_argument("--checkpoint", type=Path, default=Path("data/mil-r3d18/best.pt"))` | The trained model. The default is the frozen Stage 1 one. |
| 65 | `parser.add_argument("--output", type=Path, default=Path("data/figures"))` | Where to save the pictures. |
| 66 | `args = parser.parse_args()` | Read the options. |
| 67 | `args.output.mkdir(parents=True, exist_ok=True)` | Create the folder. |
| 69 | `device = "cuda" if torch.cuda.is_available() else "cpu"` | Use the GPU if there is one. |
| 70 | `model, _ = load_trained_model(args.checkpoint, device)` | Load the model; the threshold is not needed here. |
| 71 | `for video in args.videos:` | Handle one video at a time. |
| 72 | `frames, clip, probability, start, end = best_window(model, video, device)` | Find its most suspicious window. |
| 73 | `path = args.output / f"gradcam_{video.stem}.png"` | Name the picture after the video. |
| 74 | `cv2.imwrite(str(path), overlay(frames, grad_cam(model, clip)))` | Compute the heat map and save the picture. |
| 75 | `print(f"{video.name}: probability={probability:.4f} at {start:.1f}-{end:.1f} s -> {path}")` | Print the score and where the picture went. |
| 78 | `if __name__ == "__main__":` | Run only when started as a program. |
| 79 | `main()` | Start it. |

### 4.26 `src/demo.py`

Phase 7: the sliding-window demo.

```python
"""Slide a two-second window over a video and show the score over time."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # draw into files, without opening a window
import matplotlib.pyplot as plt
import torch

from .data import CLIP_SECONDS, preprocess_clip, read_frames
from .mil import clip_scores
from .model import load_trained_model

# The threshold equals one validation video's score, so allow for tiny rounding
# differences between a CPU and a GPU.
TOLERANCE = 1e-4


def sliding_windows(frame_count, fps, stride_seconds):
    """Return overlapping (start_frame, end_frame) windows that reach the last frame."""
    length = min(round(CLIP_SECONDS * fps), frame_count)
    step = max(1, round(stride_seconds * fps))
    starts = list(range(0, frame_count - length + 1, step))
    if starts[-1] + length < frame_count:
        starts.append(frame_count - length)
    return [(start, start + length) for start in starts]


def score_windows(model, path, windows, device):
    """Return the shoplifting probability of every window."""
    probabilities = []
    for start, end in windows:
        clip = preprocess_clip(read_frames(path, start, end)).unsqueeze(0).to(device)
        with torch.no_grad():
            probabilities.append(clip_scores(model, clip).sigmoid().item())
    return probabilities


def frame_scores(frame_count, windows, probabilities):
    """Give each frame the highest score of the windows that contain it."""
    scores = [0.0] * frame_count
    for (start, end), probability in zip(windows, probabilities):
        for frame in range(start, end):
            scores[frame] = max(scores[frame], probability)
    return scores


def write_video(source, target, scores, threshold, fps):
    """Copy the video and draw each frame's score on it."""
    capture = cv2.VideoCapture(str(source))
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for score in scores:
        ok, frame = capture.read()
        if not ok:
            break
        flagged = score >= threshold - TOLERANCE
        color = (0, 0, 255) if flagged else (0, 200, 0)  # OpenCV order: blue, green, red
        text = f"{'REVIEW' if flagged else 'ok'}  {score:.2f}"
        cv2.rectangle(frame, (0, 0), (int(size[0] * score), 12), color, -1)
        cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        writer.write(frame)
    capture.release()
    writer.release()


def plot_timeline(times, probabilities, threshold, path):
    """Draw each window's probability at the middle of the window."""
    plt.figure(figsize=(8, 3))
    plt.plot(times, probabilities, marker="o")
    plt.axhline(threshold, color="black", linestyle="--", label=f"threshold {threshold:.3f}")
    plt.ylim(0, 1)
    plt.xlabel("seconds")
    plt.ylabel("probability")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    """Score one video and save a marked copy, a plot and a table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("data/mil-r3d18/best.pt"))
    parser.add_argument("--stride", type=float, default=1.0, help="seconds between windows")
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if fps <= 0 or frame_count <= 0:
        raise SystemExit(f"could not read video: {args.video}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, threshold = load_trained_model(args.checkpoint, device)
    windows = sliding_windows(frame_count, fps, args.stride)
    probabilities = score_windows(model, args.video, windows, device)

    args.output.mkdir(parents=True, exist_ok=True)
    name = args.video.stem
    with open(args.output / f"{name}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["start_seconds", "end_seconds", "probability"])
        for (start, end), probability in zip(windows, probabilities):
            writer.writerow([start / fps, end / fps, probability])
    times = [(start + end) / 2 / fps for start, end in windows]
    plot_timeline(times, probabilities, threshold, args.output / f"{name}.png")
    scores = frame_scores(frame_count, windows, probabilities)
    write_video(args.video, args.output / f"{name}.mp4", scores, threshold, fps)

    verdict = "flag for review" if max(probabilities) >= threshold - TOLERANCE else "not flagged"
    print(f"{args.video.name}: highest probability {max(probabilities):.4f} "
          f"(threshold {threshold:.4f}) -> {verdict}")
    print(f"Saved {name}.mp4, {name}.png and {name}.csv in {args.output}")


if __name__ == "__main__":
    main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Slide a two-second window over a video and show the score over time."""` | Docstring. |
| 3 | `import argparse` | Read command-line options. |
| 4 | `import csv` | Write the table of scores. |
| 5 | `from pathlib import Path` | Import paths. |
| 7 | `import cv2` | OpenCV reads and writes video. |
| 8 | `import matplotlib` | The charting library. |
| 10 | `matplotlib.use("Agg")  # draw into files, without opening a window` | Draw to files only. |
| 11 | `import matplotlib.pyplot as plt` | The plotting functions. |
| 12 | `import torch` | PyTorch. |
| 14 | `from .data import CLIP_SECONDS, preprocess_clip, read_frames` | Window length and video functions from `data.py`. |
| 15 | `from .mil import clip_scores` | The shared scoring rule. |
| 16 | `from .model import load_trained_model` | The loader for a trained checkpoint. |
| 18 | `# The threshold equals one validation video's score, so allow for tiny rounding` | Comment: why a tolerance exists. |
| 19 | `# differences between a CPU and a GPU.` | Comment, continued. |
| 20 | `TOLERANCE = 1e-4` | Scores this close below the threshold still count as reaching it. |
| 23 | `def sliding_windows(frame_count, fps, stride_seconds):` | Define the overlapping windows. |
| 24 | `"""Return overlapping (start_frame, end_frame) windows that reach the last frame."""` | Docstring. |
| 25 | `length = min(round(CLIP_SECONDS * fps), frame_count)` | Two seconds in frames, or the whole video if shorter. |
| 26 | `step = max(1, round(stride_seconds * fps))` | Frames between window starts, at least 1. |
| 27 | `starts = list(range(0, frame_count - length + 1, step))` | Every start that leaves room for a full window. |
| 28 | `if starts[-1] + length < frame_count:` | Is the end of the video still uncovered? |
| 29 | `starts.append(frame_count - length)` | Add one last window that ends on the final frame. |
| 30 | `return [(start, start + length) for start in starts]` | Turn starts into (start, end) pairs. |
| 33 | `def score_windows(model, path, windows, device):` | Define the scoring of all windows. |
| 34 | `"""Return the shoplifting probability of every window."""` | Docstring. |
| 35 | `probabilities = []` | Collect one probability per window. |
| 36 | `for start, end in windows:` | Go through the windows. |
| 37 | `clip = preprocess_clip(read_frames(path, start, end)).unsqueeze(0).to(device)` | Read, preprocess and add the batch dimension. |
| 38 | `with torch.no_grad():` | No gradients are needed. |
| 39 | `probabilities.append(clip_scores(model, clip).sigmoid().item())` | Score and turn into a probability. |
| 40 | `return probabilities` | Return them in time order. |
| 43 | `def frame_scores(frame_count, windows, probabilities):` | Define the per-frame scores for the video overlay. |
| 44 | `"""Give each frame the highest score of the windows that contain it."""` | Docstring. |
| 45 | `scores = [0.0] * frame_count` | Start every frame at 0. |
| 46 | `for (start, end), probability in zip(windows, probabilities):` | Pair each window with its probability. |
| 47 | `for frame in range(start, end):` | Go through the frames inside that window. |
| 48 | `scores[frame] = max(scores[frame], probability)` | Keep the highest score that covers the frame. |
| 49 | `return scores` | Return one score per frame. |
| 52 | `def write_video(source, target, scores, threshold, fps):` | Define the video writer. |
| 53 | `"""Copy the video and draw each frame's score on it."""` | Docstring. |
| 54 | `capture = cv2.VideoCapture(str(source))` | Open the original video. |
| 55 | `size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))` | Its width and height. |
| 56 | `writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)` | Create an MP4 writer with the same size and frame rate. |
| 57 | `for score in scores:` | Go through the per-frame scores. |
| 58 | `ok, frame = capture.read()` | Read the next frame. |
| 59 | `if not ok:` | Stop if the video ends early. |
| 60 | `break` | Leave the loop. |
| 61 | `flagged = score >= threshold - TOLERANCE` | Is this frame at or above the threshold? |
| 62 | `color = (0, 0, 255) if flagged else (0, 200, 0)  # OpenCV order: blue, green, red` | Red for flagged, green otherwise. |
| 63 | `text = f"{'REVIEW' if flagged else 'ok'}  {score:.2f}"` | The words to show: a request for review, never a verdict of guilt. |
| 64 | `cv2.rectangle(frame, (0, 0), (int(size[0] * score), 12), color, -1)` | A bar at the top whose length is the probability. |
| 65 | `cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)` | Write the text and number. |
| 66 | `writer.write(frame)` | Add the frame to the new video. |
| 67 | `capture.release()` | Close the input. |
| 68 | `writer.release()` | Finish the output file. |
| 71 | `def plot_timeline(times, probabilities, threshold, path):` | Define the timeline chart. |
| 72 | `"""Draw each window's probability at the middle of the window."""` | Docstring. |
| 73 | `plt.figure(figsize=(8, 3))` | Start a wide figure. |
| 74 | `plt.plot(times, probabilities, marker="o")` | Plot probability against time. |
| 75 | `plt.axhline(threshold, color="black", linestyle="--", label=f"threshold {threshold:.3f}")` | Dashed line at the threshold. |
| 76 | `plt.ylim(0, 1)` | Probabilities run from 0 to 1. |
| 77 | `plt.xlabel("seconds")` | Label time. |
| 78 | `plt.ylabel("probability")` | Label probability. |
| 79 | `plt.legend()` | Show the legend. |
| 80 | `plt.tight_layout()` | Fit everything. |
| 81 | `plt.savefig(path, dpi=150)` | Save the picture. |
| 82 | `plt.close()` | Close the figure. |
| 85 | `def main():` | Define the program's main function. |
| 86 | `"""Score one video and save a marked copy, a plot and a table."""` | Docstring. |
| 87 | `parser = argparse.ArgumentParser(description=__doc__)` | Set up option reading. |
| 88 | `parser.add_argument("video", type=Path)` | The video to check. |
| 89 | `parser.add_argument("--checkpoint", type=Path, default=Path("data/mil-r3d18/best.pt"))` | The trained model to use. |
| 90 | `parser.add_argument("--stride", type=float, default=1.0, help="seconds between windows")` | How far the window moves each step. |
| 91 | `parser.add_argument("--output", type=Path, default=Path("data/demo"))` | Where the three output files go. |
| 92 | `args = parser.parse_args()` | Read the options. |
| 94 | `capture = cv2.VideoCapture(str(args.video))` | Open the video. |
| 95 | `fps = capture.get(cv2.CAP_PROP_FPS)` | Its frame rate. |
| 96 | `frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))` | Its frame count. |
| 97 | `capture.release()` | Close it. |
| 98 | `if fps <= 0 or frame_count <= 0:` | Is the information unusable? |
| 99 | `raise SystemExit(f"could not read video: {args.video}")` | Stop with a clear message. |
| 101 | `device = "cuda" if torch.cuda.is_available() else "cpu"` | Use the GPU if there is one. |
| 102 | `model, threshold = load_trained_model(args.checkpoint, device)` | Load the model and its threshold. |
| 103 | `windows = sliding_windows(frame_count, fps, args.stride)` | Cut the video into windows. |
| 104 | `probabilities = score_windows(model, args.video, windows, device)` | Score them. |
| 106 | `args.output.mkdir(parents=True, exist_ok=True)` | Create the output folder. |
| 107 | `name = args.video.stem` | The video's name without its extension. |
| 108 | `with open(args.output / f"{name}.csv", "w", newline="", encoding="utf-8") as file:` | Open the CSV file. |
| 109 | `writer = csv.writer(file)` | Make a CSV writer. |
| 110 | `writer.writerow(["start_seconds", "end_seconds", "probability"])` | Write the column names. |
| 111 | `for (start, end), probability in zip(windows, probabilities):` | Go through windows and scores. |
| 112 | `writer.writerow([start / fps, end / fps, probability])` | Write one row in seconds. |
| 113 | `times = [(start + end) / 2 / fps for start, end in windows]` | The middle of each window, for the chart. |
| 114 | `plot_timeline(times, probabilities, threshold, args.output / f"{name}.png")` | Save the chart. |
| 115 | `scores = frame_scores(frame_count, windows, probabilities)` | Work out each frame's score. |
| 116 | `write_video(args.video, args.output / f"{name}.mp4", scores, threshold, fps)` | Save the marked video. |
| 118 | `verdict = "flag for review" if max(probabilities) >= threshold - TOLERANCE else "not flagged"` | The video is flagged if any window reaches the threshold. |
| 119 | `print(f"{args.video.name}: highest probability {max(probabilities):.4f} "` | Print the highest score. |
| 120 | `f"(threshold {threshold:.4f}) -> {verdict}")` | Print the threshold and result (second half of the same print). |
| 121 | `print(f"Saved {name}.mp4, {name}.png and {name}.csv in {args.output}")` | Say where the files are. |
| 124 | `if __name__ == "__main__":` | Run only when started as a program. |
| 125 | `main()` | Start it. |

### 4.27 `src/check_overlap.py`

Groups videos that share footage, and reports any overlap between splits.

```python
"""Find videos that were cut from the same recording, and keep them in one split."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .data import read_split

SIZE = (160, 120)  # width, height used to compare frames
PIXEL_CHANGE = 20  # grey levels (0-255) before a pixel counts as different
MAX_CHANGED = 0.01  # two frames match if under 1% of their pixels differ
MIN_SHARED = 0.1  # a pair overlaps if 1 in 10 sampled frames match in step
STEP = 10  # sample every 10th frame of the first video


def grey_frames(path):
    """Return every frame of a video, small and grey, shape (frames, 120, 160)."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), SIZE))
    capture.release()
    if not frames:
        raise ValueError(f"could not read video: {path}")
    return np.stack(frames)


def shared_fraction(first, second):
    """Return how much of `first` also appears in `second` at one steady time shift."""
    rough = second[:, ::4, ::4].reshape(len(second), -1).astype(np.int16)
    samples = range(0, len(first), STEP)
    shifts = []
    for index in samples:
        small = first[index, ::4, ::4].ravel().astype(np.int16)
        nearest = int(np.abs(rough - small).mean(axis=1).argmin())  # quick search
        difference = np.abs(first[index].astype(np.int16) - second[nearest])
        if (difference > PIXEL_CHANGE).mean() < MAX_CHANGED:  # careful check
            shifts.append(nearest - index)
    if not shifts:
        return 0.0
    # Real shared footage matches at the same time shift again and again.
    best = max(sum(abs(shift - other) <= 2 for shift in shifts) for other in shifts)
    return best / len(samples)


def shared_pairs(paths, data_root):
    """Compare every pair of videos and return (first, second, share) for those that overlap."""
    with ThreadPoolExecutor() as pool:  # several comparisons at once
        frames = dict(zip(paths, pool.map(lambda path: grey_frames(data_root / path), paths)))
        digest = {path: hashlib.sha256((data_root / path).read_bytes()).hexdigest() for path in paths}

        def compare(pair):
            a, b = pair
            if digest[a] == digest[b]:
                return a, b, 1.0  # byte-for-byte the same file
            return a, b, max(shared_fraction(frames[a], frames[b]),
                             shared_fraction(frames[b], frames[a]))

        results = pool.map(compare, combinations(paths, 2))
        return [result for result in results if result[2] >= MIN_SHARED]


def group_videos(paths, pairs):
    """Put videos that are linked by shared footage, directly or in a chain, in one group."""
    parent = {path: path for path in paths}

    def first_of_group(path):
        while parent[path] != path:
            path = parent[path]
        return path

    for a, b, _ in pairs:
        first, second = sorted((first_of_group(a), first_of_group(b)))
        parent[second] = first
    return {path: first_of_group(path).lower() for path in paths}


def write_groups(rows, groups):
    """Save the new group of every video in splits/groups.csv."""
    with open("splits/groups.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["path", "label", "group"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "group": groups[row["path"]]})


def main():
    """Report footage shared between splits, or group the videos before splitting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--write-groups", action="store_true", help="rewrite splits/groups.csv")
    args = parser.parse_args()

    rows = read_split("splits/groups.csv")
    paths = [row["path"] for row in rows]
    pairs = shared_pairs(paths, args.data_root)

    if args.write_groups:
        groups = group_videos(paths, pairs)
        write_groups(rows, groups)
        print(f"{len(pairs)} overlapping pairs: {len(paths)} videos in {len(set(groups.values()))} groups")
        return

    split_of = {row["path"]: split for split in ("train", "val", "test")
                for row in read_split(Path("splits") / f"{split}.csv")}
    leaks = [(a, b, share) for a, b, share in pairs if split_of[a] != split_of[b]]
    for a, b, share in leaks:
        print(f"{split_of[a]:5} {a}  <->  {split_of[b]:5} {b}  ({share:.0%} shared)")
    print(f"{len(leaks)} overlapping pairs cross a split border")


if __name__ == "__main__":
    main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Find videos that were cut from the same recording, and keep them in one split."""` | Docstring. |
| 3 | `import argparse` | Read command-line options. |
| 4 | `import csv` | Write the group table. |
| 5 | `import hashlib` | `hashlib` fingerprints a file to find exact copies. |
| 6 | `from concurrent.futures import ThreadPoolExecutor` | Run several comparisons at once. |
| 7 | `from itertools import combinations` | `combinations` lists every pair once. |
| 8 | `from pathlib import Path` | Import paths. |
| 10 | `import cv2` | OpenCV reads videos. |
| 11 | `import numpy as np` | NumPy compares frames. |
| 13 | `from .data import read_split` | The project's split reader. |
| 15 | `SIZE = (160, 120)  # width, height used to compare frames` | Frames are compared at 160 x 120. |
| 16 | `PIXEL_CHANGE = 20  # grey levels (0-255) before a pixel counts as different` | How different a grey value must be to count. |
| 17 | `MAX_CHANGED = 0.01  # two frames match if under 1% of their pixels differ` | Two frames match if fewer than 1% of pixels differ. |
| 18 | `MIN_SHARED = 0.1  # a pair overlaps if 1 in 10 sampled frames match in step` | Report a pair when at least 10% of the samples match in step. |
| 19 | `STEP = 10  # sample every 10th frame of the first video` | Check every 10th frame. |
| 22 | `def grey_frames(path):` | Define the video reader. |
| 23 | `"""Return every frame of a video, small and grey, shape (frames, 120, 160)."""` | Docstring. |
| 24 | `capture = cv2.VideoCapture(str(path))` | Open the video. |
| 25 | `frames = []` | Collect frames here. |
| 26 | `while True:` | Keep reading. |
| 27 | `ok, frame = capture.read()` | Get the next frame. |
| 28 | `if not ok:` | Stop at the end. |
| 29 | `break` | Leave the loop. |
| 30 | `frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), SIZE))` | Make it grey and small, to save memory. |
| 31 | `capture.release()` | Close the video. |
| 32 | `if not frames:` | Nothing read? |
| 33 | `raise ValueError(f"could not read video: {path}")` | Fail loudly. |
| 34 | `return np.stack(frames)` | Return one array of all frames. |
| 37 | `def shared_fraction(first, second):` | Define the comparison of two videos. |
| 38 | `"""Return how much of `first` also appears in `second` at one steady time shift."""` | Docstring. |
| 39 | `rough = second[:, ::4, ::4].reshape(len(second), -1).astype(np.int16)` | An even smaller copy of the second video, for a quick search. |
| 40 | `samples = range(0, len(first), STEP)` | The frames of the first video to test. |
| 41 | `shifts = []` | Time shifts of the matching frames. |
| 42 | `for index in samples:` | Go through the samples. |
| 43 | `small = first[index, ::4, ::4].ravel().astype(np.int16)` | Shrink the sampled frame the same way. |
| 44 | `nearest = int(np.abs(rough - small).mean(axis=1).argmin())  # quick search` | Find the most similar frame in the other video. |
| 45 | `difference = np.abs(first[index].astype(np.int16) - second[nearest])` | Measure the difference at 160 x 120. |
| 46 | `if (difference > PIXEL_CHANGE).mean() < MAX_CHANGED:  # careful check` | Do nearly all pixels agree? |
| 47 | `shifts.append(nearest - index)` | Remember how far apart in time the two frames are. |
| 48 | `if not shifts:` | Did nothing match? |
| 49 | `return 0.0` | Then nothing is shared. |
| 50 | `# Real shared footage matches at the same time shift again and again.` | Comment: why the time shift matters. |
| 51 | `best = max(sum(abs(shift - other) <= 2 for shift in shifts) for other in shifts)` | Count the matches that agree on one shift, within 2 frames. |
| 52 | `return best / len(samples)` | Return them as a share of all samples. |
| 55 | `def shared_pairs(paths, data_root):` | Define the comparison of every pair. |
| 56 | `"""Compare every pair of videos and return (first, second, share) for those that overlap."""` | Docstring. |
| 57 | `with ThreadPoolExecutor() as pool:  # several comparisons at once` | Start a group of worker threads. |
| 58 | `frames = dict(zip(paths, pool.map(lambda path: grey_frames(data_root / path), paths)))` | Read every video's frames. |
| 59 | `digest = {path: hashlib.sha256((data_root / path).read_bytes()).hexdigest() for path in paths}` | Fingerprint every file. |
| 61 | `def compare(pair):` | Define the comparison of one pair. |
| 62 | `a, b = pair` | The two videos. |
| 63 | `if digest[a] == digest[b]:` | Are the files byte-for-byte the same? |
| 64 | `return a, b, 1.0  # byte-for-byte the same file` | Then everything is shared. |
| 65 | `return a, b, max(shared_fraction(frames[a], frames[b]),` | Otherwise compare both ways and keep the larger share. |
| 66 | `shared_fraction(frames[b], frames[a]))` | The second half of that comparison. |
| 68 | `results = pool.map(compare, combinations(paths, 2))` | Compare every pair once. |
| 69 | `return [result for result in results if result[2] >= MIN_SHARED]` | Keep the pairs that share enough. |
| 72 | `def group_videos(paths, pairs):` | Define the grouping. |
| 73 | `"""Put videos that are linked by shared footage, directly or in a chain, in one group."""` | Docstring. |
| 74 | `parent = {path: path for path in paths}` | At first every video leads only to itself. |
| 76 | `def first_of_group(path):` | Define how to find the video that names a group. |
| 77 | `while parent[path] != path:` | Follow the links. |
| 78 | `path = parent[path]` | Move one link up. |
| 79 | `return path` | This is the group's first video. |
| 81 | `for a, b, _ in pairs:` | Go through the overlapping pairs. |
| 82 | `first, second = sorted((first_of_group(a), first_of_group(b)))` | Find the two groups' names, in alphabetical order. |
| 83 | `parent[second] = first` | Join the second group to the first. |
| 84 | `return {path: first_of_group(path).lower() for path in paths}` | Give every video its group name. |
| 87 | `def write_groups(rows, groups):` | Define the writer of the group table. |
| 88 | `"""Save the new group of every video in splits/groups.csv."""` | Docstring. |
| 89 | `with open("splits/groups.csv", "w", newline="", encoding="utf-8") as file:` | Replace the group table. |
| 90 | `writer = csv.DictWriter(file, fieldnames=["path", "label", "group"])` | Set its three columns. |
| 91 | `writer.writeheader()` | Write the column names. |
| 92 | `for row in rows:` | Go through the videos. |
| 93 | `writer.writerow({**row, "group": groups[row["path"]]})` | Write the video with its new group. |
| 96 | `def main():` | Define the program's main function. |
| 97 | `"""Report footage shared between splits, or group the videos before splitting."""` | Docstring. |
| 98 | `parser = argparse.ArgumentParser(description=__doc__)` | Set up option reading. |
| 99 | `parser.add_argument("--data-root", type=Path, default=Path("data"))` | Where the videos are. |
| 100 | `parser.add_argument("--write-groups", action="store_true", help="rewrite splits/groups.csv")` | Ask for new groups instead of a report. |
| 101 | `args = parser.parse_args()` | Read the options. |
| 103 | `rows = read_split("splits/groups.csv")` | Read the list of all videos. |
| 104 | `paths = [row["path"] for row in rows]` | Their paths. |
| 105 | `pairs = shared_pairs(paths, args.data_root)` | Find all overlaps. |
| 107 | `if args.write_groups:` | Grouping mode? |
| 108 | `groups = group_videos(paths, pairs)` | Build the groups. |
| 109 | `write_groups(rows, groups)` | Save them. |
| 110 | `print(f"{len(pairs)} overlapping pairs: {len(paths)} videos in {len(set(groups.values()))} groups")` | Print the totals. |
| 111 | `return` | Stop here in grouping mode. |
| 113 | `split_of = {row["path"]: split for split in ("train", "val", "test")` | Look up which split each video is in. |
| 114 | `for row in read_split(Path("splits") / f"{split}.csv")}` | The second half of that table. |
| 115 | `leaks = [(a, b, share) for a, b, share in pairs if split_of[a] != split_of[b]]` | An overlap between two splits is a leak. |
| 116 | `for a, b, share in leaks:` | Go through the leaks. |
| 117 | `print(f"{split_of[a]:5} {a}  <->  {split_of[b]:5} {b}  ({share:.0%} shared)")` | Print each one. |
| 118 | `print(f"{len(leaks)} overlapping pairs cross a split border")` | Print how many; it should be 0. |
| 121 | `if __name__ == "__main__":` | Run only when started as a program. |
| 122 | `main()` | Start it. |

### 4.28 `tests/test_analysis.py`

Tests for the Phase 7 code and the overlap check.

```python
"""Checks for the error list, Grad-CAM and the demo windows. No dataset needed."""

import numpy as np
import pytest
import torch
from torch import nn

from src.check_overlap import group_videos, shared_fraction
from src.demo import frame_scores, sliding_windows
from src.errors import find_errors
from src.final_run import run_split
from src.gradcam import grad_cam


class TinyModel(nn.Module):
    """A frozen one-layer stand-in with the same layer4 and fc names as R3D-18."""

    def __init__(self):
        super().__init__()
        self.layer4 = nn.Conv3d(3, 4, 3, stride=2, padding=1)
        self.fc = nn.Linear(4, 2)
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, batch):
        return self.fc(self.layer4(batch).mean(dim=(2, 3, 4)))


def test_find_errors_separates_false_alarms_from_misses():
    rows = [{"label": label, "predicted_label": predicted}
            for label, predicted in (("0", "1"), ("1", "0"), ("1", "1"), ("0", "0"))]
    false_alarms, missed = find_errors(rows)
    assert false_alarms == [rows[0]]
    assert missed == [rows[1]]


def test_grad_cam_matches_the_clip_size_even_with_a_frozen_model():
    torch.manual_seed(0)
    heat = grad_cam(TinyModel(), torch.rand(3, 16, 32, 32))
    assert heat.shape == (16, 32, 32)
    assert 0 <= heat.min() and heat.max() <= 1


def test_sliding_windows_overlap_and_reach_the_end():
    assert sliding_windows(95, 30, 1.0) == [(0, 60), (30, 90), (35, 95)]
    assert sliding_windows(40, 30, 1.0) == [(0, 40)]


def test_each_frame_takes_the_highest_covering_score():
    assert frame_scores(4, [(0, 3), (1, 4)], [0.2, 0.9]) == [0.2, 0.9, 0.9, 0.9]


def test_shared_footage_is_found_even_when_cut_at_a_different_time():
    random = np.random.default_rng(0)
    recording = random.integers(0, 256, (80, 120, 160), dtype=np.uint8)
    other = random.integers(0, 256, (60, 120, 160), dtype=np.uint8)
    assert shared_fraction(recording[:60], recording[20:]) > 0.6
    assert shared_fraction(recording[:60], other) == 0.0


def test_videos_linked_in_a_chain_share_one_group():
    pairs = [("B", "C", 0.9), ("A", "B", 0.6)]
    assert group_videos(["A", "B", "C", "D"], pairs) == {"A": "a", "B": "a", "C": "a", "D": "d"}


def test_final_run_refuses_to_overwrite_an_earlier_one(tmp_path):
    (tmp_path / "final-val").mkdir()
    with pytest.raises(SystemExit):
        run_split(tmp_path / "best.pt", "val", tmp_path)
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Checks for the error list, Grad-CAM and the demo windows. No dataset needed."""` | Docstring. |
| 3 | `import numpy as np` | NumPy makes fake frames. |
| 4 | `import pytest` | The testing tool. |
| 5 | `import torch` | PyTorch. |
| 6 | `from torch import nn` | Network building blocks. |
| 8 | `from src.check_overlap import group_videos, shared_fraction` | The grouping and overlap comparison. |
| 9 | `from src.demo import frame_scores, sliding_windows` | The demo's window functions. |
| 10 | `from src.errors import find_errors` | The mistake finder. |
| 11 | `from src.final_run import run_split` | The final test runner. |
| 12 | `from src.gradcam import grad_cam` | Grad-CAM. |
| 15 | `class TinyModel(nn.Module):` | A tiny stand-in model, so no pretrained weights are needed. |
| 16 | `"""A frozen one-layer stand-in with the same layer4 and fc names as R3D-18."""` | Docstring. |
| 18 | `def __init__(self):` | Its setup. |
| 19 | `super().__init__()` | Start as any PyTorch module does. |
| 20 | `self.layer4 = nn.Conv3d(3, 4, 3, stride=2, padding=1)` | One 3D convolution playing the role of `layer4`. |
| 21 | `self.fc = nn.Linear(4, 2)` | The two-class head. |
| 22 | `for parameter in self.parameters():` | Go through the weights. |
| 23 | `parameter.requires_grad = False` | Freeze them, like the real encoder. |
| 25 | `def forward(self, batch):` | How data flows through it. |
| 26 | `return self.fc(self.layer4(batch).mean(dim=(2, 3, 4)))` | Convolve, average, classify. |
| 29 | `def test_find_errors_separates_false_alarms_from_misses():` | Test the mistake finder. |
| 30 | `rows = [{"label": label, "predicted_label": predicted}` | Make four rows, one per outcome. |
| 31 | `for label, predicted in (("0", "1"), ("1", "0"), ("1", "1"), ("0", "0"))]` | The four combinations of label and prediction. |
| 32 | `false_alarms, missed = find_errors(rows)` | Run the function. |
| 33 | `assert false_alarms == [rows[0]]` | The flagged Normal video is a false alarm. |
| 34 | `assert missed == [rows[1]]` | The unflagged Shoplifting video is a miss. |
| 37 | `def test_grad_cam_matches_the_clip_size_even_with_a_frozen_model():` | Test Grad-CAM on a frozen model. |
| 38 | `torch.manual_seed(0)` | Make the random numbers repeatable. |
| 39 | `heat = grad_cam(TinyModel(), torch.rand(3, 16, 32, 32))` | Compute a heat map. |
| 40 | `assert heat.shape == (16, 32, 32)` | It has the clip's frames, height and width. |
| 41 | `assert 0 <= heat.min() and heat.max() <= 1` | Its values stay between 0 and 1. |
| 44 | `def test_sliding_windows_overlap_and_reach_the_end():` | Test the windows. |
| 45 | `assert sliding_windows(95, 30, 1.0) == [(0, 60), (30, 90), (35, 95)]` | The last window is added so frame 95 is covered. |
| 46 | `assert sliding_windows(40, 30, 1.0) == [(0, 40)]` | A short video is one window. |
| 49 | `def test_each_frame_takes_the_highest_covering_score():` | Test the per-frame scores. |
| 50 | `assert frame_scores(4, [(0, 3), (1, 4)], [0.2, 0.9]) == [0.2, 0.9, 0.9, 0.9]` | Overlaps take the higher score. |
| 53 | `def test_shared_footage_is_found_even_when_cut_at_a_different_time():` | Test the overlap check. |
| 54 | `random = np.random.default_rng(0)` | A seeded random generator. |
| 55 | `recording = random.integers(0, 256, (80, 120, 160), dtype=np.uint8)` | An invented recording of 80 noise frames. |
| 56 | `other = random.integers(0, 256, (60, 120, 160), dtype=np.uint8)` | An unrelated one. |
| 57 | `assert shared_fraction(recording[:60], recording[20:]) > 0.6` | Two cuts from one recording are recognised. |
| 58 | `assert shared_fraction(recording[:60], other) == 0.0` | Unrelated footage is not. |
| 61 | `def test_videos_linked_in_a_chain_share_one_group():` | Test the grouping. |
| 62 | `pairs = [("B", "C", 0.9), ("A", "B", 0.6)]` | B overlaps C, and A overlaps B. |
| 63 | `assert group_videos(["A", "B", "C", "D"], pairs) == {"A": "a", "B": "a", "C": "a", "D": "d"}` | A, B and C form one group; D stays alone. |
| 66 | `def test_final_run_refuses_to_overwrite_an_earlier_one(tmp_path):` | Test the one-run guard. |
| 67 | `(tmp_path / "final-val").mkdir()` | Pretend an earlier run exists. |
| 68 | `with pytest.raises(SystemExit):` | The program must stop. |
| 69 | `run_split(tmp_path / "best.pt", "val", tmp_path)` | Try to run again. |

### 4.29 `src/final_run.py`

The one-time test run. `--split val` rehearses it.

```python
"""Score the test videos once with the chosen model and its validation threshold."""

import argparse
import json
from pathlib import Path

import torch

from .data import clip_windows, read_split
from .demo import TOLERANCE, score_windows
from .evaluate import Prediction, video_metrics, write_results
from .model import load_trained_model


def run_split(checkpoint, split, data_root):
    """Score one split with a saved model. Refuse to overwrite an earlier run."""
    output = checkpoint.parent / f"final-{split}"
    if output.exists():
        raise SystemExit(f"{output} already exists. The test set is run once.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, threshold = load_trained_model(checkpoint, device)

    predictions = []
    for row in read_split(f"splits/{split}.csv"):
        path = data_root / row["path"]
        fps, windows = clip_windows(path)
        probabilities = score_windows(model, path, windows, device)
        best = max(range(len(windows)), key=probabilities.__getitem__)
        start, end = windows[best]
        predictions.append(Prediction(row["path"], int(row["label"]), probabilities[best],
                                      start / fps, end / fps))

    # The threshold comes from validation and is not tuned again.
    metrics = video_metrics(predictions, threshold - TOLERANCE)
    write_results(output, predictions, metrics, name=split)
    return metrics


def main():
    """Read the settings and report the result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True,
                        help="use val to rehearse; use test once, for the final number")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(json.dumps(run_split(args.checkpoint, args.split, args.data_root), indent=2))


if __name__ == "__main__":
    main()
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `"""Score the test videos once with the chosen model and its validation threshold."""` | Docstring. |
| 3 | `import argparse` | Read command-line options. |
| 4 | `import json` | Print the metrics as JSON. |
| 5 | `from pathlib import Path` | Import paths. |
| 7 | `import torch` | PyTorch. |
| 9 | `from .data import clip_windows, read_split` | The video windows and the split reader. |
| 10 | `from .demo import TOLERANCE, score_windows` | The rounding tolerance and the window scorer from the demo. |
| 11 | `from .evaluate import Prediction, video_metrics, write_results` | The result record, metrics and result writer. |
| 12 | `from .model import load_trained_model` | The loader for a trained checkpoint. |
| 15 | `def run_split(checkpoint, split, data_root):` | Define the run over one split. |
| 16 | `"""Score one split with a saved model. Refuse to overwrite an earlier run."""` | Docstring. |
| 17 | `output = checkpoint.parent / f"final-{split}"` | Results go next to the model, in `final-val` or `final-test`. |
| 18 | `if output.exists():` | Was this split already run? |
| 19 | `raise SystemExit(f"{output} already exists. The test set is run once.")` | Stop, so the test result cannot be replaced by another try. |
| 20 | `device = "cuda" if torch.cuda.is_available() else "cpu"` | Use the GPU if there is one. |
| 21 | `model, threshold = load_trained_model(checkpoint, device)` | Load the model and its validation threshold. |
| 23 | `predictions = []` | Collect one prediction per video. |
| 24 | `for row in read_split(f"splits/{split}.csv"):` | Go through the split. |
| 25 | `path = data_root / row["path"]` | The video file. |
| 26 | `fps, windows = clip_windows(path)` | The same windows used in validation. |
| 27 | `probabilities = score_windows(model, path, windows, device)` | Score every window. |
| 28 | `best = max(range(len(windows)), key=probabilities.__getitem__)` | Find the highest one. |
| 29 | `start, end = windows[best]` | Its time in frames. |
| 30 | `predictions.append(Prediction(row["path"], int(row["label"]), probabilities[best],` | Record the video's result. |
| 31 | `start / fps, end / fps))` | The second half of that record: the window in seconds. |
| 33 | `# The threshold comes from validation and is not tuned again.` | Comment: the threshold is fixed. |
| 34 | `metrics = video_metrics(predictions, threshold - TOLERANCE)` | Measure the results. The tolerance covers GPU rounding. |
| 35 | `write_results(output, predictions, metrics, name=split)` | Save the metrics and the per-video table. |
| 36 | `return metrics` | Return the metrics. |
| 39 | `def main():` | Define the program's main function. |
| 40 | `"""Read the settings and report the result."""` | Docstring. |
| 41 | `parser = argparse.ArgumentParser(description=__doc__)` | Set up option reading. |
| 42 | `parser.add_argument("--checkpoint", type=Path, required=True)` | Which model; you must choose it. |
| 43 | `parser.add_argument("--split", choices=("val", "test"), required=True,` | Which split; you must name it, so the test set is never run by accident. |
| 44 | `help="use val to rehearse; use test once, for the final number")` | The second half of that option: its help text. |
| 45 | `parser.add_argument("--data-root", type=Path, default=Path("data"))` | Where the videos are. |
| 46 | `args = parser.parse_args()` | Read the options. |
| 47 | `print(json.dumps(run_split(args.checkpoint, args.split, args.data_root), indent=2))` | Run and print. |
| 50 | `if __name__ == "__main__":` | Run only when started as a program. |
| 51 | `main()` | Start it. |

### 4.30 `notebooks/10_analysis_demo.ipynb`

Look at the finished model: its test result, its mistakes, and one video scored over time.

#### Cell: the saved test result

```python
CHECKPOINT = Path("data/mil-r3d18-stage2/best.pt")
saved = CHECKPOINT.parent / "final-test" / "test_metrics.json"

print(saved.read_text() if saved.is_file() else "No saved result here. See docs/test_results.md.")
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `CHECKPOINT = Path("data/mil-r3d18-stage2/best.pt")` | The fine-tuned model. |
| 2 | `saved = CHECKPOINT.parent / "final-test" / "test_metrics.json"` | Where `final_run` saved the one test result. |
| 4 | `print(saved.read_text() if saved.is_file() else "No saved result here. See docs/test_results.md.")` | Print it, or say where to find it. Nothing is scored again. |

#### Cell: the mistakes (optional)

```python
SHOW_ERRORS = False

if SHOW_ERRORS:
    from IPython.display import Image, display

    from src import errors

    figures = "data/notebooks/figures"
    sys.argv = ["errors", "--results", str(CHECKPOINT.parent), "--data-root", str(DATA_ROOT),
                "--output", figures]
    errors.main()
    display(Image(filename=f"{figures}/scores.png"))
    display(Image(filename=f"{figures}/confusion.png"))
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `SHOW_ERRORS = False` | Off until the trained model is available. |
| 3 | `if SHOW_ERRORS:` | Run only when switched on. |
| 4 | `from IPython.display import Image, display` | Import the tools that show a picture under the cell. |
| 6 | `from src import errors` | Import the error analysis script. |
| 8 | `figures = "data/notebooks/figures"` | Folder for the figures. |
| 9 | `sys.argv = ["errors", "--results", str(CHECKPOINT.parent), "--data-root", str(DATA_ROOT),` | Point the script at the model's validation results and the dataset. |
| 10 | `"--output", figures]` | Save the figures in that folder. |
| 11 | `errors.main()` | List the false alarms and missed thefts, and save the figures. |
| 12 | `display(Image(filename=f"{figures}/scores.png"))` | Show every video's score. |
| 13 | `display(Image(filename=f"{figures}/confusion.png"))` | Show the confusion matrix. |

#### Cell: score plot and Grad-CAM (optional)

```python
SCORE_VIDEO = False

if SCORE_VIDEO:
    from IPython.display import Image, display

    import cv2
    import torch

    from src import demo, gradcam
    from src.data import read_split
    from src.model import load_trained_model

    video = DATA_ROOT / read_split("splits/val.csv")[-1]["path"]  # a shoplifting video
    shared = [str(video), "--checkpoint", str(CHECKPOINT), "--output", "data/notebooks/demo"]

    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, threshold = load_trained_model(CHECKPOINT, device)
    windows = demo.sliding_windows(frame_count, fps, 1.0)
    probabilities = demo.score_windows(model, video, windows, device)
    times = [(start + end) / 2 / fps for start, end in windows]
    Path("data/notebooks/demo").mkdir(parents=True, exist_ok=True)
    demo.plot_timeline(times, probabilities, threshold, f"data/notebooks/demo/{video.stem}.png")

    sys.argv = ["gradcam", *shared]
    gradcam.main()
    display(Image(filename=f"data/notebooks/demo/{video.stem}.png"))
    display(Image(filename=f"data/notebooks/demo/gradcam_{video.stem}.png"))
```

| Line | Code | What it does |
| ---: | --- | --- |
| 1 | `SCORE_VIDEO = False` | Off until the trained model is available. |
| 3 | `if SCORE_VIDEO:` | Run only when switched on. |
| 4 | `from IPython.display import Image, display` | Import the tools that show a picture under the cell. |
| 6 | `import cv2` | Import OpenCV to read the video details. |
| 7 | `import torch` | Import PyTorch. |
| 9 | `from src import demo, gradcam` | Import the demo and Grad-CAM functions. |
| 10 | `from src.data import read_split` | Import the split reader. |
| 11 | `from src.model import load_trained_model` | Import the model loader. |
| 13 | `video = DATA_ROOT / read_split("splits/val.csv")[-1]["path"]  # a shoplifting video` | Take the last validation video, which is a shoplifting one. The test set is left alone. |
| 14 | `shared = [str(video), "--checkpoint", str(CHECKPOINT), "--output", "data/notebooks/demo"]` | The video, model and output folder for Grad-CAM. |
| 16 | `capture = cv2.VideoCapture(str(video))` | Open the video. |
| 17 | `fps = capture.get(cv2.CAP_PROP_FPS)` | Frames per second. |
| 18 | `frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))` | Number of frames. |
| 19 | `capture.release()` | Close the video. |
| 20 | `device = "cuda" if torch.cuda.is_available() else "cpu"` | Use the GPU if there is one. |
| 21 | `model, threshold = load_trained_model(CHECKPOINT, device)` | Load the model and its threshold. |
| 22 | `windows = demo.sliding_windows(frame_count, fps, 1.0)` | Cut two-second windows, starting one second apart. |
| 23 | `probabilities = demo.score_windows(model, video, windows, device)` | Score every window. |
| 24 | `times = [(start + end) / 2 / fps for start, end in windows]` | The middle of each window, in seconds. |
| 25 | `Path("data/notebooks/demo").mkdir(parents=True, exist_ok=True)` | Create the output folder. |
| 26 | `demo.plot_timeline(times, probabilities, threshold, f"data/notebooks/demo/{video.stem}.png")` | Draw the score over time with the threshold line. No video is written. |
| 28 | `sys.argv = ["gradcam", *shared]` | Set the Grad-CAM arguments. |
| 29 | `gradcam.main()` | Save the picture of where the model looked. |
| 30 | `display(Image(filename=f"data/notebooks/demo/{video.stem}.png"))` | Show the score over time. |
| 31 | `display(Image(filename=f"data/notebooks/demo/gradcam_{video.stem}.png"))` | Show the Grad-CAM picture. |

### 4.31 `experiments/ucf/download_ucf.py`

Part of the [UCF-Crime experiment](../experiments/ucf/REPORT.md). It downloads the 50 shoplifting and 150 normal videos.

```python
"""Download the UCF-Crime videos used in this experiment (about 7.4 GB) into data/."""

import hashlib
import json
import re
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path
```

- The docstring says what the script does. The `import` lines load standard Python tools: `hashlib` for checksums, `json` to read the website's file list, `re` for name patterns, `shutil` to copy a download to disk, and `urllib` to open web addresses.

```python
SITE = "https://huggingface.co"
REPO = "mteb/ucf-crime"
# Folder on the website, local folder, number of videos, size limit in bytes, file name pattern.
PARTS = [
    ("videos/Shoplifting", "data/ucf-crime-shoplifting", 50, 2_700_000_000,
     r"Shoplifting\d{3}_x264\.mp4"),
    ("videos/Testing_Normal", "data/ucf-crime-normal", 150, 4_800_000_000,
     r"Normal_Videos_\d{3}_x264\.mp4"),
]
```

- `SITE` and `REPO` say where the videos are.
- `PARTS` has one entry per set: the website folder, the local folder, the expected number of videos, the largest total size allowed and the pattern every file name must match.

```python
for folder, local, count, limit, pattern in PARTS:
    with urllib.request.urlopen(f"{SITE}/api/datasets/{REPO}/tree/main/{folder}") as response:
        files = [item for item in json.load(response) if item["type"] == "file"]
    if len(files) != count or sum(item["size"] for item in files) > limit:
        sys.exit(f"{folder} is not what this experiment used")
```

- The loop handles one set at a time. It asks the website for the folder's file list and stops if the count or size is not what the experiment used.

```python
    out = Path(local)
    out.mkdir(parents=True, exist_ok=True)
    for number, item in enumerate(files, start=1):
        name = item["path"].rsplit("/", 1)[-1]
        if not re.fullmatch(pattern, name):
            sys.exit(f"unexpected file name: {name!r}")
        target = out / name
        if not target.exists():
            part = out / (name + ".part")  # renamed only after the whole file has arrived
            url = f"{SITE}/datasets/{REPO}/resolve/main/{folder}/{urllib.parse.quote(name)}"
            with urllib.request.urlopen(url, timeout=120) as response, open(part, "wb") as file:
                shutil.copyfileobj(response, file)
            part.replace(target)
        # The website publishes a SHA-256 checksum for every video.
        if hashlib.sha256(target.read_bytes()).hexdigest() != item["lfs"]["oid"]:
            sys.exit(f"{target} is damaged: delete it and run again")
        print(f"{number}/{count} {name} ok", flush=True)
```

- `mkdir` creates the local folder. For each file, the name is checked against the pattern, so a strange name cannot be written to disk.
- A video that already exists is not downloaded again. A new one is first written to a `.part` file and renamed when complete, so a stopped download is not mistaken for a video.
- `hashlib.sha256` computes a fingerprint of the file. If it differs from the website's, the file is damaged and the script stops.

### 4.32 `experiments/ucf/make_ucf_splits.py`

Builds the training, validation and held-out lists for the experiment.

```python
"""Add the UCF videos to the MNNIT train and validation lists, and hold some out for testing."""

import csv
import random
from pathlib import Path

from_data = Path("data")
out = from_data / "ucf-run" / "splits"
```

- The imports load the CSV, random number and path tools. `from_data` is the video folder and `out` is where the new lists go.

```python
# Normal videos filmed in the same place get one group, so they stay in one list.
# Read as: video 876 joins the group of video 063.
SAME_PLACE = {"876": "063", "934": "933", "894": "893", "904": "903", "905": "903",
              "937": "936", "915": "907", "910": "909", "870": "869"}
# These three shop videos are always held out, so the demo can show them unseen.
ALWAYS_TEST = ("Shoplifting018_", "Shoplifting022_", "Shoplifting047_")
```

- `SAME_PLACE` lists normal videos filmed in the same place, so they can share a group.
- `ALWAYS_TEST` names three shop videos that are always held out.

```python
def group_of(path):
    """Return the group name of a video: itself, unless it shares a place with another one."""
    if "Normal_Videos_" in path:
        number = path.split("_")[-2]
        path = path.replace(number, SAME_PLACE.get(number, number))
    return path.lower()
```

- `group_of` returns a video's group name. For a normal video it swaps the number for the first video of the same place. The name is put in lower case.

```python
def videos(folder):
    """List a folder's videos as paths relative to data/."""
    return [f"{folder}/{video.name}" for video in sorted((from_data / folder).glob("*.mp4"))]
```

- `videos` lists the `.mp4` files of one folder, in sorted order.

```python
out.mkdir(parents=True, exist_ok=False)  # never overwrite the lists of an earlier run
rng = random.Random(42)
ucf = {"train": [], "val": [], "test": []}
# Split thefts and normal videos separately, so every list gets both.
for label, folder in ((1, "ucf-crime-shoplifting"), (0, "ucf-crime-normal")):
    groups = {}
    for path in videos(folder):
        groups.setdefault(group_of(path), []).append(path)

    first = [group for group in groups if any(name.lower() in group for name in ALWAYS_TEST)]
    rest = sorted(group for group in groups if group not in first)
    rng.shuffle(rest)
    order = first + rest

    # About 20% of the groups go to test, 15% to validation and the rest to training.
    test_end = round(0.2 * len(order))
    val_end = test_end + round(0.15 * len(order))
    parts = {"test": order[:test_end], "val": order[test_end:val_end], "train": order[val_end:]}
    for name, chosen in parts.items():
        ucf[name] += [{"path": path, "label": label, "group": group}
                      for group in chosen for path in groups[group]]
```

- `exist_ok=False` stops the script instead of overwriting older lists. `Random(42)` shuffles the same way every run.
- The outer loop handles thefts (label 1) and normal videos (label 0) separately. Videos are collected by group.
- The three fixed groups go first, so they land in the test part. The other groups are shuffled.
- About 20% of groups go to test, 15% to validation and the rest to training.

```python
for name, rows in ucf.items():
    if name == "test":
        target = "ucf_test"  # UCF only; the MNNIT test list is left as it is
    else:
        target = name
        with open(f"splits/{name}.csv", newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file)) + rows
    with open(out / f"{target}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("path", "label", "group"))
        writer.writeheader()
        writer.writerows(rows)
    thefts = sum(str(row["label"]) == "1" for row in rows)
    print(f"{target}: {len(rows)} videos, {thefts} shoplifting")
```

- For training and validation, the MNNIT rows are put before the UCF rows. The test list holds UCF videos only and is saved as `ucf_test.csv`.
- `DictWriter` writes the file, and the last line prints how many videos and thefts it has.

### 4.33 `experiments/ucf/train_ucf.py`

Runs the same two training stages on the new lists and saves the new model in `data/ucf-run/`.

```python
"""Run the project's two training stages on the MNNIT + UCF lists, leaving the old model alone.

The project scripts read splits/ from the current folder, so this script moves into data/ucf-run/.
Some UCF videos are very long, so their clips are read a few at a time to save memory.
"""

import os
import sys
from pathlib import Path

import torch
```

- The imports load `torch` and the path tools.

```python
REPO = Path.cwd()
RUN = REPO / "data" / "ucf-run"
sys.path.insert(0, str(REPO))  # so that "src" can be imported

from src import data, finetune, mil, train  # noqa: E402

LONG = 300  # windows (10 minutes)
```

- `REPO` is the project folder and `RUN` is where this experiment saves its work. Adding `REPO` to `sys.path` lets Python find `src`.
- `LONG` is 300 windows: longer videos would need too much memory at once.

```python
class LazyClips:
    """Behaves like the tensor of all clips, but reads clips only when they are asked for."""

    def __init__(self, path, windows, training, model_name):
        self.path, self.windows = path, windows
        self.training, self.model_name = training, model_name

    def __getitem__(self, part):
        """Read the clips in one slice, such as clips[0:4]."""
        return torch.stack([
            data.preprocess_clip(data.read_frames(self.path, start, end),
                                 self.training, self.model_name)
            for start, end in self.windows[part]])

    def split(self, size):
        """Give the clips in batches, like Tensor.split."""
        for first in range(0, len(self.windows), size):
            yield self[first:first + size]
```

- `LazyClips` looks like the tensor of all clips but stores only the video path and the windows.
- `__getitem__` reads and prepares just the clips that are asked for. `split` hands them out in batches.

```python
def video_clips(path, training=False, model_name="r3d18"):
    """Load a short video as usual, and a long one lazily."""
    fps, windows = data.clip_windows(path)
    if len(windows) <= LONG:
        return data.video_clips(path, training, model_name)
    times = [(start / fps, end / fps) for start, end in windows]
    return LazyClips(path, windows, training, model_name), times
```

- This replaces `data.video_clips`. A short video is loaded as usual. A long one is returned as `LazyClips` with the same time windows.

```python
# Make both training stages use the function above.
mil.video_clips = finetune.video_clips = video_clips
data_root = str(REPO / "data")
stage1, stage2 = RUN / "stage1", RUN / "stage2"
os.chdir(RUN)
```

- The first line makes `mil.py` and `finetune.py` use the new function.
- `os.chdir(RUN)` moves into the experiment folder, so the training scripts read its `splits/`.

```python
# Stage 1 trains only the last layer. It is skipped if it already finished.
if not (stage1 / "best.pt").is_file():
    sys.argv = ["train", "--data-root", data_root, "--output", str(stage1)]
    train.main()
```

- `sys.argv` imitates typing options on the command line. Stage 1 runs only if it has not produced `best.pt` yet.

```python
# Stage 2 also fine-tunes layer4. It continues from the last saved epoch.
sys.argv = ["finetune", "--data-root", data_root, "--stage1", str(stage1 / "best.pt"),
            "--output", str(stage2)]
if (stage2 / "latest.pt").is_file():
    sys.argv.append("--resume")
finetune.main()
```

- Stage 2 starts from the Stage 1 result. `--resume` is added if an earlier run saved `latest.pt`.

### 4.34 `experiments/ucf/score.py`

Compares the old and new models on the held-out UCF videos.

```python
"""Score the held-out UCF videos with the old and the new model."""

import csv
import sys
from pathlib import Path

import torch
```

- The imports load the CSV and path tools and `torch`.

```python
REPO = Path.cwd()
sys.path.insert(0, str(REPO))  # so that "src" can be imported

from src import data  # noqa: E402
from src.mil import clip_scores  # noqa: E402
from src.model import load_trained_model  # noqa: E402
```

- This makes `src` importable and loads the functions that read clips, score them and load a saved model.

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
models = {  # each entry is (model, threshold)
    "old": load_trained_model(REPO / "data/mil-r3d18-stage2/best.pt", device),
    "new": load_trained_model(REPO / "data/ucf-run/stage2/best.pt", device),
}
```

- `device` is the graphics card if there is one. `models` holds the old and new model, each with its own threshold.

```python
results = []
for row in data.read_split(REPO / "data/ucf-run/splits/ucf_test.csv"):
    path = REPO / "data" / row["path"]
    fps, windows = data.clip_windows(path)
```

- The loop takes one held-out video at a time and lists its windows.

```python
    # Read every clip once and give it to both models.
    scores = {name: [] for name in models}
    for first in range(0, len(windows), 4):
        clips = torch.stack([data.preprocess_clip(data.read_frames(path, start, end))
                             for start, end in windows[first:first + 4]]).to(device)
        with torch.no_grad():
            for name, (model, _) in models.items():
                scores[name] += clip_scores(model, clips).sigmoid().tolist()
```

- Clips are read four at a time and given to both models, so each is decoded only once. `no_grad` means nothing is learned, and `sigmoid` turns a score into a number from 0 to 1.

```python
    result = {"path": row["path"], "label": int(row["label"]), "windows": len(windows)}
    for name, (_, threshold) in models.items():
        best = max(range(len(windows)), key=scores[name].__getitem__)  # most suspicious clip
        limit = threshold - 1e-4  # small margin for rounding differences
        result[f"{name}_score"] = round(scores[name][best], 4)
        result[f"{name}_at_seconds"] = round(windows[best][0] / fps, 1)
        result[f"{name}_flagged"] = int(scores[name][best] >= limit)
        result[f"{name}_windows_flagged"] = sum(score >= limit for score in scores[name])
    results.append(result)
    print(result, flush=True)
```

- For each model it keeps the highest score, the second where that clip starts, whether the video is flagged and how many windows pass the threshold.
- `limit` is the threshold minus a tiny margin, for rounding differences between computers.

```python
output = REPO / "data/demo-ucf"
output.mkdir(parents=True, exist_ok=True)
with open(output / "scores.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
```

- All results are saved to `data/demo-ucf/scores.csv`.

```python
for name, (_, threshold) in models.items():
    for label, kind in ((1, "shoplifting"), (0, "normal")):
        group = [result for result in results if result["label"] == label]
        flagged = sum(result[f"{name}_flagged"] for result in group)
        print(f"{name} (threshold {threshold:.4f}): flagged {flagged} of {len(group)} {kind} videos")
```

- The last loop prints, for each model, how many shoplifting and normal videos it flagged.

## 5. Concepts

- **3D convolution:** a small filter slides over height, width and time, so it can respond to movement.
- **2D convolution and frame averaging** use height and width inside each frame. Averaging the resulting features gives equal weight to the 16 frames. Their order does not affect that average.
- **Residual block:** a block adds its input back to its output (a shortcut). This lets deep networks train. R3D-18 is built from these.
- **Transfer learning:** start from weights learned on a bigger dataset (`model.py`).
- **Freezing:** `requires_grad = False`. **BatchNorm** layers also keep running statistics that freezing does not protect; `eval()` in `mil.py` does.
- **Fine-tuning** updates a pretrained model on the new example videos. In Stage 2, `layer4` uses a smaller learning rate than the head to make more gradual changes.
- **Gradient accumulation** adds gradients from several videos before one optimizer step. We divide each loss by the number of videos in its group so the step uses the average.
- **Mixed precision** uses lower precision for eligible GPU operations. The loss scaler helps keep small gradients representable and unscales them before the optimizer update.
- **Logits, softmax, sigmoid:** the raw outputs are logits. `sigmoid(theft − normal)` equals the softmax probability of theft.
- **Loss, optimizer, learning rate:** how wrong we are; how weights are changed; how big each change is.
- **Overfitting:** memorising the training videos instead of learning the pattern. Watched with validation data.
- **Data leakage:** information about validation or test videos reaching training.
- **Grad-CAM:** a heat map of which parts of a clip pushed the score toward shoplifting (`gradcam.py`). It weights each `layer4` channel by its gradient. It shows where the model looked, not whether it was right.

## 6. Common errors

| Message | Fix |
| --- | --- |
| `No module named ...` | activate the project environment, then `pip install -r requirements.txt` |
| `No module named src` | run the command from the project folder, with `python -m` |
| download fails in `build_model` | the first run needs internet for the pretrained weights |
| `could not read video` | check the dataset is extracted under `data/` |
| `FileExistsError` in `make_splits` | expected: the splits are already saved |
| results look stale after replacing videos | delete `train-features.pt` and `val-features.pt` |
| the evaluation command cannot find `best.pt` | use the same `--model` and any custom `--output` you used for training |
| Stage 2 cannot find the Stage 1 checkpoint | pass `--stage1` with the path to the frozen R3D-18 head, or attach the private `stage1.pt` input on Kaggle |
| Kaggle cannot clone the private repository | enable internet and grant the notebook access to its `GITHUB_TOKEN` secret |
| Stage 2 resume cannot find `latest.pt` | use the previous Stage 2 output folder, or attach the saved Kaggle outputs with `best.pt` and `latest.pt` |

## 7. Questions an examiner might ask

**Why freeze R3D-18?** We have only 127 training videos. Training millions of weights on so few would overfit.

**Why can we average 2D features before the head?** The head is linear with a bias. It makes the same score when you apply it after averaging the features as when you average the scores from each frame.

**What does this comparison tell us?** The two frozen models use the same clips and MIL training. Their convolution dimensions, pretrained weights and normalization differ, so any performance gap measures the whole encoder setup.

**Why max pooling?** A theft lasts a short moment. An average would let the many ordinary clips hide it.

**Why rerun just the winning clip for Stage 2?** With a fixed set of weights, the gradient of a maximum follows the score that won. Scoring first and keeping only that clip's graph saves memory. Both passes use the same crop and stored BatchNorm statistics.

**How can weights train in `eval()` mode?** `eval()` controls the behavior of layers such as BatchNorm. PyTorch still computes gradients for parameters with `requires_grad=True` during the second pass.

**What is the weakness of max pooling?** One strange clip in a normal video causes a false alarm.

**Why are some videos grouped?** Many files are overlapping cuts of one recording. Splitting those would leak answers into validation and test, so all of them share one group (`check_overlap.py`).

**Is the validation score trustworthy?** It is optimistic: the same videos chose the epoch and the threshold. The untouched test set gives the honest number.

**What would predicting "shoplifting" for everything score on validation?** Precision 0.5, recall 1.0, F1 0.667. A model must beat that.

**Can this be used in a real shop?** Not on this evidence: the data is small and staged in a university lab. Actors and rooms can repeat across splits. Any flag needs a human to review it, and false accusations, bias and privacy must be addressed.
