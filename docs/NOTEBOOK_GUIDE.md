# Notebook guide

This guide walks through the notebooks one at a time: what each one is for, what every part does, why we did it that way, what you should see when you run it, and questions you might be asked about it.

It covers notebooks 01 to 10. For the `.py` files, see [CODE_GUIDE.md](CODE_GUIDE.md).

## Contents

- [Before you start](#before-you-start)
- [01 - Getting to know the videos](#01---getting-to-know-the-videos)
- [02 - Splitting the videos](#02---splitting-the-videos)
- [03 - Preparing the videos](#03---preparing-the-videos)
- [04 - The model](#04---the-model)
- [05 - Learning from one label per video](#05---learning-from-one-label-per-video)
- [06 - Training, stage 1](#06---training-stage-1)
- [07 - Training, stage 2](#07---training-stage-2-fine-tuning)
- [08 - Measuring how well it does](#08---measuring-how-well-it-does)
- [09 - Tests](#09---tests)
- [10 - How did we do?](#10---how-did-we-do)
- [Limits of the project](#limits-of-the-project)
- [Word list](#word-list)

---

## Before you start

### The whole project in one picture

```
videos (.mp4)
   |  01  look at them
   |  02  split into train / validation / test
   |  03  cut into 2-second clips of 16 frames
   v
R3D-18, pretrained (04)
   |  05  score every clip, keep the highest one for the video
   |  06  stage 1: train only the new last layer
   |  07  stage 2: also train the last block (layer4)
   v
one probability per video  ->  compare with a threshold  ->  flag or not
   |  08  metrics
   |  10  final test, mistakes, plots
```

### How every notebook starts

The first code cell is the same everywhere.

- It looks for the project folder (the one containing `src/`), either where you started, one level up, or in the Kaggle location, and moves there. This is why paths like `splits/train.csv` work.
- `sys.path.insert(...)` lets Python find our code.
- `DATA_ROOT` is where the videos are: `data/` on your computer, or the folder under `/kaggle/input` on Kaggle.

### How code is shared between notebooks

Each notebook **shows** the code for its own step. When it needs something from an earlier step, it imports it from one file:

```python
from src.notebook_code import read_split, video_clips
```

`src/notebook_code.py` is divided into sections (Data, Model, MIL, and so on), one for each step.

### The switches

Anything slow is behind a switch set to `False`, so "Run All" is quick and safe.

| Notebook | Switch | What it turns on |
| --- | --- | --- |
| 01 | `SCAN_ALL` | check all videos, not just four |
| 02 | `CHECK_OVERLAP` | compare every pair of videos (several minutes) |
| 05 | `ENCODE_VALIDATION` | run the validation videos through the model |
| 06 | `RUN_REAL_TRAINING` | stage 1 training |
| 07 | `RUN_STAGE2`, `RESUME` | stage 2 training |
| 08 | `EVALUATE_SAVED_RUN` | score the model trained in notebook 06 |
| 10 | `SHOW_ERRORS`, `SCORE_VIDEO` | mistake plots, score over time, heat map |

Training from a notebook saves into `data/notebooks/`, so it does not replace the main models in `data/mil-r3d18/` and `data/mil-r3d18-stage2/`.

### Why some notebooks build a `sys.argv` list

Several `main()` functions were written to take command-line options such as `--data-root`. A notebook has no command line, so we fill in `sys.argv` by hand and then call `main()`.

---

## 01 - Getting to know the videos

**Goal:** know the data before doing anything with it. How many videos, how long, what size, and are any broken?

**Needs:** the videos in `DATA_ROOT/Dataset/Normal` and `DATA_ROOT/Dataset/Shoplifting`.
**Produces:** printed numbers only. Nothing is saved.

### `inspect_video(path)`

It opens one video with OpenCV and reads it **frame by frame to the end**.

- `fps` and `declared_frames` come from the file's own description of itself.
- `frames` is counted by actually reading them.
- `label` is the folder name. That is where our labels come from.
- `broken` is true if nothing could be read, the frame rate is missing, or the counted frames do not match the declared number.

Why read every frame? A damaged file can still claim to have 300 frames. Only reading it shows the truth.

### `print_summary(videos)`

Prints the number of videos per class, the shortest, median, longest and total length, how many videos have each size and frame rate, and a list of broken files.

### `main()` and "Let's try it"

`main()` is the command-line version that scans everything. The last cell takes two videos of each class (`found[:2]`), or all of them with `SCAN_ALL = True`.

**What you see with the switch off:** 4 videos, all 640 x 480 at 30 fps, about 10 to 12 seconds long, 0 broken.

**For the whole dataset** (from [data_report.md](data_report.md)):

| Class | Videos | Shortest | Median | Longest |
| --- | ---: | ---: | ---: | ---: |
| Normal | 90 | 5.23 s | 11.20 s | 20.67 s |
| Shoplifting | 92 | 7.03 s | 10.87 s | 13.47 s |

174 videos are 640 x 480 and 8 are 1920 x 1080. All are 30 fps and none are broken.

**You might be asked**

- *Is the data balanced?* Yes, 90 against 92.
- *Why does the video size not matter later?* Notebook 03 resizes every frame to the same size.

---

## 02 - Splitting the videos

**Goal:** make three sets that do not leak into each other.

| Set | Used for |
| --- | --- |
| train | the model learns from it |
| validation | choosing the best round and the threshold |
| test | one final measurement |

**Needs:** `splits/groups.csv` (one row per video: path, label, group).
**Produces:** `train.csv`, `val.csv`, `test.csv` (already saved, so the notebook only checks them).

### The idea of a group

Some videos were cut from the same recording. If one piece is in training and another in testing, the model is tested on something it has already seen, and the score looks better than it really is. This is called **leakage**. Videos that share footage get the same group, and a group always goes into one set as a whole.

### Part 1: making the splits

**Settings:** the target shares are 70% train, 15% validation, 15% test. `ATTEMPTS = 64`.

**`split_error(counts, totals, ratio)`** measures how far a set is from its fair share. For each class it takes (share it has − share it should have)² and adds them. 0 means perfect.

**`assign_groups(videos, seed)`** does the splitting:

1. Collect the videos of each group, and count the classes in each group.
2. Repeat 64 times:
   - shuffle the group names, then sort by size so the biggest go first (big groups are hardest to place, so place them while there is room);
   - give each group to the set whose balance improves the most by taking it (`cost`);
   - work out the total error.
3. Keep the attempt with the lowest error where every set has both classes.

`seed=42` fixes the random order, so you get the same split every time.

**`write_splits`** opens each file with mode `"x"`, which refuses to overwrite. We cannot replace our splits by accident.

**`main()`** would read the groups and write the three files. The notebook does not call it.

### "Checking our splits"

It runs `assign_groups` again, asserts that the result is **exactly** the saved files, and asserts that no group appears in two sets.

**What you see:**

```
train: 127 videos (64 shoplifting)
val: 28 videos (14 shoplifting)
test: 27 videos (14 shoplifting)
No group is shared between splits.
```

There are 90 groups in total, 21 of them hold more than one video, and the largest holds 16.

### Part 2: finding shared footage

This is how the groups were made.

**Settings:** frames are compared as 160 x 120 grey pictures. A pixel counts as different if it differs by more than 20 grey levels. Two frames match if under 1% of pixels differ. A pair overlaps if at least 10% of sampled frames match. Every 10th frame is sampled.

- **`grey_frames(path)`** loads a whole video as small grey frames. Smaller and grey means much faster.
- **`shared_fraction(first, second)`**, for every 10th frame of the first video:
  1. finds the most similar frame in the second video using an even smaller copy (quick search);
  2. checks that pair again at 160 x 120 (careful check);
  3. if they match, remembers the **time shift** (position in second minus position in first).

  Real shared footage matches with the same shift again and again. A chance look-alike does not. So the result is the size of the largest set of matches whose shifts agree within 2 frames, divided by the number of samples.
- **`shared_pairs`** compares every pair, in both directions, using several threads. Files with the same SHA-256 fingerprint are identical and count as 100% shared.
- **`group_videos`** links them. If A overlaps B and B overlaps C, all three become one group, even if A and C share nothing. (This method is called *union-find*.)
- **`write_groups`** saves the groups to `splits/groups.csv`.
- **`main()`** without `--write-groups` only reports **leaks**: overlapping pairs that sit in different sets.

The last cell runs that leak report when `CHECK_OVERLAP = True`.

**You might be asked**

- *Why not split videos at random?* Pieces of one recording would end up in training and testing.
- *Why have validation and test?* We make choices using validation, so its score is slightly flattering. The test set was not used for any choice.
- *Can the same person appear in train and test?* Yes. We group by shared footage, not by person or room.

---

## 03 - Preparing the videos

**Goal:** turn each video, whatever its length or size, into identical blocks of numbers.

**Needs:** a video and `splits/train.csv`.
**Produces:** in memory, tensors of shape `(3, 16, 112, 112)`: 3 colours, 16 frames, 112 x 112 pixels.

### Settings

| Name | Value | Meaning |
| --- | --- | --- |
| `CLIP_SECONDS` | 2.0 | length of one window |
| `NUM_FRAMES` | 16 | frames taken from each window |
| `RESIZE_WIDTH`, `RESIZE_HEIGHT` | 171, 128 | size after resizing |
| `CROP_SIZE` | 112 | final square |
| `R3D_MEAN`, `R3D_STD` | | colour statistics of Kinetics-400 |
| `IMAGENET_MEAN`, `IMAGENET_STD` | | colour statistics of ImageNet (for ResNet-18) |

The sizes are the ones R3D-18 was pretrained with, so we use the same.

### `read_split(split_csv)`

Reads a split file into a list of rows such as `{"path": ..., "label": "0", "group": ...}`. The label is text at this point.

### `clip_windows(video_path)` - step 1

At 30 fps a window is 60 frames. Windows sit one after another: 0-60, 60-120, and so on. If frames are left over, one more window is added that ends exactly at the last frame, so it overlaps the one before it. A video shorter than 2 seconds becomes a single window.

Example: a 320-frame video gives 0-60, 60-120, 120-180, 180-240, 240-300 and 260-320. That is 6 windows.

### `read_frames(video_path, start, end)` - step 2

- `np.linspace` picks 16 positions spread evenly from the first to the last frame of the window (about one frame in four).
- It jumps to `start`, then reads forward, keeping only the chosen frames.
- Each is resized to 171 x 128, and converted from OpenCV's BGR colour order to RGB.

Result: `(16, 128, 171, 3)`.

### `preprocess_clip(frames, training, model_name)` - steps 3 and 4

- **Crop** 112 x 112. In training the position is random. Otherwise it is the centre.
- **Flip** left to right half of the time, only in training.
- The same crop and flip apply to all 16 frames, so the movement stays consistent.
- `permute` reorders the axes to the order PyTorch wants: colour, time, height, width.
- Divide by 255 to get values from 0 to 1.
- **Normalize:** `(value − mean) / std`, so the numbers look like what the pretrained model saw.

The random crop and flip are **data augmentation**: the model sees slightly different versions and has a harder time memorizing.

### `video_clips(path, ...)`

Does all the steps for every window of a video, and returns the clips along with each window's start and end in seconds.

### "Let's try it"

Takes the first training video.

**What you see:** `Dataset/Normal/Normal (1).mp4: label 0, 6 windows, clip shape (3, 16, 112, 112)`, then a 4 x 4 grid of the 16 frames. To draw them, the normalization is undone first (`clip * std + mean`).

**You might be asked**

- *Why 16 frames and not all 60?* The model expects 16, and neighbouring frames are nearly the same.
- *Do you lose information?* Yes. Very quick movements and small objects can be lost, because of the skipped frames and the small picture.
- *Why is there no augmentation in validation and test?* We want the same result every time.

---

## 04 - The model

**Goal:** reuse a model that already understands video, and teach it our question.

**Needs:** the pretrained weights (downloaded by torchvision the first time).
**Produces:** a model in memory.

### R3D-18 and ResNet-18

- **R3D-18** is an 18-layer network with **3D convolutions**: it looks across height, width **and time**, so it can learn movement. It was pretrained on Kinetics-400, a large collection of videos of 400 human actions.
- **ResNet-18** looks at one picture at a time and was pretrained on ImageNet. It is our **baseline**: if a model that ignores movement did just as well, movement would not be helping.

### `build_model(model_name)`

1. Load the chosen network with its pretrained weights.
2. **Freeze** every weight (`requires_grad = False`), so training cannot change them.
3. Replace the last layer (`fc`) with a new one with 2 outputs: normal and shoplifting. A new layer is trainable by default.

This is called **transfer learning**. We have only 127 training videos, far too few to train a video network from nothing.

### `load_trained_model(checkpoint, device)`

Builds the model, then loads what we trained: always the last layer (`head`), and `layer4` too if the file is from stage 2. It returns the model and the **threshold** saved with it. `.eval()` switches the model to prediction mode.

### "Let's try it"

Feeds in a clip that is completely black, only to check the shapes.

**What you see:**

```
Trainable: ['fc.weight', 'fc.bias']
Output shape: (1, 2)
```

Only the new layer can learn, and there are two outputs for one clip.

**You might be asked**

- *What is a layer's "head"?* The last layer, which turns features into the answer.
- *Why freeze?* With little data, changing everything would mostly memorize the training videos.

---

## 05 - Learning from one label per video

**Goal:** solve a problem with our labels. We know **whether** a video contains shoplifting, not **when**. A theft video also has many ordinary seconds.

### Multiple Instance Learning (MIL)

A video is a **bag** of clips.

- A theft video has **at least one** suspicious clip.
- A normal video has **none**.

So the video's score is the score of its **most suspicious clip**. This is called **max pooling**.

### `VideoBag`

What we keep for one video: its path, label, one row of features per clip, and the time of each clip. **Features** are the 512 numbers the model produces just before the last layer, a summary of the clip.

### `encode_batch(model, clips, model_name)`

For R3D-18, one call gives one feature row per clip. ResNet-18 only takes pictures, so the 16 frames go through one by one and their features are **averaged**. That average forgets the order of the frames.

### `load_bags(...)`

Turns a whole split into bags.

1. **Cache check.** If a saved file exists and was made with the same split list, seed, training flag and model, it is reused.
2. Otherwise build the frozen model and replace `fc` with `nn.Identity()`, which passes the 512 features straight out.
3. For each video: make the clips, run them 4 at a time under `torch.no_grad()` (no learning, less memory), and store the features.
4. Save the cache.

Because the frozen part never changes, each clip only needs to be encoded **once**. That is why stage 1 training is fast.

Two lines (building an extra model, and drawing one random number) only keep the random crops identical to our earlier recorded run.

> Careful: the cache does not notice changes to the preprocessing code. If you change notebook 03, delete the saved feature files.

### `clip_scores(head, features)` and `bag_scores(head, bags)`

The head gives two numbers per clip. The score is `shoplifting − normal`. Passing it through **sigmoid** gives a probability from 0 to 1. `bag_scores` takes the maximum clip score of each video.

### "A small example"

A made-up head that copies its input as the shoplifting output, and two videos:

| Video | Clip scores | Video score | Probability |
| --- | --- | ---: | ---: |
| theft | -2, 3, -1 | 3 | 0.95 |
| normal | -3, -2 | -2 | 0.12 |

One high clip is enough to make the whole video suspicious.

The last cell encodes the real validation videos when `ENCODE_VALIDATION = True`.

**You might be asked**

- *Why maximum and not average?* A short theft would be drowned by all the ordinary clips.
- *What is the weakness?* One wrong high clip flags the whole video.
- *Does the model know when the theft happens?* It was never told. The highest clip is a hint, not a confirmed time.

---

## 06 - Training, stage 1

**Goal:** train only the new last layer.

**Needs:** `splits/train.csv`, `splits/val.csv`, the videos.
**Produces:** `best.pt`, cached features, `validation_metrics.json`, `validation_windows.csv`.

### `check_no_leakage`

Stops with an error if a path or a group is in both training and validation.

### `train_epoch(...)`

An **epoch** is one pass over all training videos.

1. Shuffle the videos.
2. Take them 8 at a time (a **batch**).
3. Get each video's score (its highest clip).
4. Compute the **loss**, how wrong the scores are: binary cross-entropy.
5. `zero_grad`, `backward`, `step`: clear the old gradients, work out how each weight affected the loss, and adjust the weights.

`pos_weight` is (normal videos ÷ theft videos). It gives both classes equal weight. Ours are 63 and 64, so it is close to 1.

### `fit_head(...)`

- Creates the head (512 inputs, 2 outputs) and the **AdamW** optimizer.
- After each epoch it scores the validation videos and picks a threshold.
- Keeps the epoch with the highest validation **F1**. If two are equal, the lower validation loss wins.
- **Early stopping:** after 8 epochs without improvement it stops.
- At the end it reloads the best epoch and saves the results.

### `main()` and the settings

| Setting | Value | Meaning |
| --- | --- | --- |
| batch size | 8 | videos per step |
| epochs | 40 at most | |
| patience | 8 | early stopping |
| seed | 42 | repeatable results |
| learning rate | 0.001 | size of each adjustment |
| weight decay | 0.0001 | discourages large weights |

Training videos are encoded with `training=True`, so each clip gets **one** random crop and flip, which is then cached and used in every epoch.

### "Can it learn at all?"

Eight made-up videos with one number each: -1 for normal, +1 for theft. If the loss did not fall on something this easy, the training code would be broken.

**What you see:** `Loss went from 0.748 to 0.018`.

### "Training on the real videos"

Set `RUN_REAL_TRAINING = True` and choose `MODEL = "r3d18"` or `"resnet18"`.

**Our saved run:** best epoch 24, threshold 0.504, validation F1 0.857, ROC-AUC 0.862, confusion matrix `[[12, 2], [2, 12]]`. That came from 764 training clips and 171 validation clips.

The baseline, ResNet-18, reached F1 0.765 and ROC-AUC 0.653, so looking at movement helps here.

**You might be asked**

- *What is overfitting?* Doing well on training videos and worse on new ones. Early stopping and freezing are our defences.
- *Why F1 to choose the epoch and not accuracy?* F1 focuses on catching thefts without too many false alarms.

---

## 07 - Training, stage 2 (fine-tuning)

**Goal:** let the last block of the network, `layer4`, adapt to our videos too.

**Needs:** the stage 1 `best.pt`, the videos, and preferably a GPU.
**Produces:** `best.pt`, `latest.pt`, validation results.

Features cannot be cached now, because `layer4` changes during training. Every epoch reads the videos again, which makes this much slower.

### `score_clips`

Scores two clips at a time without learning. On a GPU it uses **autocast**, which computes in lower precision to save memory.

### `train_epoch`

For each video:

1. Make its clips, with a new random crop and flip each epoch.
2. Score them all without learning, and find the highest.
3. Run **only that clip** again, this time with learning on.

This is MIL again, and it fits in a small GPU. The optimizer steps after every 8 videos; dividing the loss by the batch size makes that equal to one batch of 8. `GradScaler` stops very small numbers from rounding to zero in low precision.

### `predict_split`

Scores validation videos the normal way: centre crop, no flip, highest window.

### `save_checkpoint` and `restore_model`

A **checkpoint** is a saved state. It is written to a temporary file first and then renamed, so an interrupted save cannot destroy the previous one. `restore_model` loads `layer4` and the head.

### `fit`

- `model.eval()` keeps the **BatchNorm** averages as they were learned on Kinetics. Our batches are too small to estimate new ones.
- Unfreezes `layer4`.
- Two learning rates: **0.0001** for `layer4`, which already knows a lot, and **0.001** for the head.
- Starts from the stage 1 head, or from `latest.pt` with `--resume`.
- Keeps the best epoch by validation F1, then lower loss. Stops after 8 epochs without improvement, or 12 in total.

### Running it

`RUN_STAGE2 = True` trains into `data/notebooks/mil-r3d18-stage2`. It starts from `data/mil-r3d18/best.pt`, the main stage 1 model.

**Our saved run:** best epoch 2, threshold 0.702, validation F1 0.929, ROC-AUC 0.913, confusion matrix `[[13, 1], [1, 13]]`.

GPU training is not exactly repeatable, so a new run can give slightly different numbers.

**You might be asked**

- *Why not unfreeze the whole network?* Too little data, and too much memory.
- *Why is the best epoch so early?* The model fits 127 videos quickly. After that it starts to overfit.
- *Why train the head first?* A random head would send noisy signals into `layer4`.

---

## 08 - Measuring how well it does

**Goal:** turn scores into decisions, and measure them.

**Needs:** for the real run, the model from notebook 06 (keep `MODEL` the same in both).

### The four outcomes

| | Predicted normal | Predicted theft |
| --- | --- | --- |
| **Really normal** | true negative (TN) | false positive (FP), a false alarm |
| **Really theft** | false negative (FN), a miss | true positive (TP), a catch |

This table is the **confusion matrix**, written `[[TN, FP], [FN, TP]]`.

| Metric | Formula | Question it answers |
| --- | --- | --- |
| Accuracy | (TP + TN) / all | How often are we right? |
| Precision | TP / (TP + FP) | When we flag, how often are we right? |
| Recall | TP / (TP + FN) | How many thefts did we catch? |
| F1 | 2 × P × R / (P + R) | One number balancing the two |
| ROC-AUC | | How often does a random theft score above a random normal video? 0.5 is guessing, 1.0 is perfect |

ROC-AUC does not depend on the threshold. The other four do.

### `Prediction` and `video_prediction`

A video's result: path, label, probability, and the time of the window that gave it. `video_prediction` takes the highest clip score, applies sigmoid, and records that window. `predict_videos` does this for all cached bags.

### `choose_threshold`

The **threshold** is the line: at or above it, we flag the video. The function tries every probability seen on validation as the line, keeps the one with the best F1, and on a tie takes the one nearest 0.5.

It is chosen on **validation** only. Choosing it on test would be cheating.

### `video_metrics`, `validation_result`, `write_results`

They compute the metrics (with scikit-learn), add the validation loss used to compare epochs, and save a JSON file of metrics and a CSV with one row per video.

### `main()`

Loads the saved model and its saved threshold, scores validation again, and writes the results.

### "A small example"

Three made-up videos with threshold 0.5:

| Video | Label | Probability | Result |
| --- | --- | ---: | --- |
| normal-a | normal | 0.2 | correct |
| normal-b | normal | 0.6 | false alarm |
| theft-a | theft | 0.8 | caught |

So TN 1, FP 1, FN 0, TP 1. Precision 0.5, recall 1.0, F1 0.667. ROC-AUC is 1.0, because the theft still scores above both normal videos. It shows that a model can rank perfectly and still be wrong with a badly placed threshold.

The last cell scores our stage 1 run when `EVALUATE_SAVED_RUN = True`.

**You might be asked**

- *Which matters more here, precision or recall?* A miss means a theft goes unseen. A false alarm wastes a person's time, or accuses someone innocent. The system should only suggest a review, and a person decides.

---

## 09 - Tests

It runs the project's automatic tests with `pytest` and prints the result. No dataset is needed.

The tests check the pieces on small made-up inputs, and check that the notebook code still matches the `.py` files.

**What you see:** all tests pass (23 at the time of writing).

---

## 10 - How did we do?

**Goal:** the final result, the mistakes, and what the model reacts to. It uses the fine-tuned stage 2 model.

The four parts each define a `main()`, and each new one replaces the one before. **Run the cells in order**, or a switch may call the wrong `main()`.

### Part 1: the final test

**`run_split(checkpoint, split, data_root)`**

1. **Refuses to run** if results already exist. The test set is run once.
2. Loads the model and the threshold.
3. For every video, scores each window and keeps the highest.
4. Computes metrics with the threshold chosen on validation. It subtracts a tiny `TOLERANCE` (0.0001), so that rounding differences between computers do not flip a video that sits exactly on the line.

It uses `score_windows`, which this notebook shows again in Part 3.

**The cell does not run the test again.** It only prints the saved `final-test/test_metrics.json`.

**Result on 27 test videos:**

| | Predicted normal | Predicted theft |
| --- | ---: | ---: |
| Really normal (13) | 13 | 0 |
| Really theft (14) | 4 | 10 |

| Accuracy | Precision | Recall | F1 | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: |
| 0.85 | 1.00 | 0.71 | 0.83 | 0.88 |

No false alarms, but 4 thefts were missed. The test score is lower than validation (F1 0.93), which is expected: validation chose the epoch and the threshold. With 27 videos, one video changes recall by about 0.07.

### Part 2: the mistakes

This part uses the **validation** videos, not the test videos.

- `read_results` loads the saved rows and metrics.
- `find_errors` separates false alarms from missed thefts.
- `plot_scores` draws one dot per video at its probability, in a row for each true class, with a dashed line at the threshold. Good models put the two rows on opposite sides.
- `plot_confusion` draws the 2 x 2 table as coloured squares.
- `save_frames` saves 8 frames from the window that decided each wrong video, so we can look at what confused the model.

Set `SHOW_ERRORS = True`. Pictures go to `data/notebooks/figures`.

### Part 3: how the score changes over a video

- `sliding_windows` makes 2-second windows that start **every second**, so they overlap. This gives a smoother line than the windows used for the test.
- `score_windows` gives a probability for each window.
- `plot_timeline` draws probability against time, with the threshold as a dashed line.

Because these windows differ from the test windows, the highest point can differ a little from the video's test score.

**Extra, AI-assisted:** `frame_scores`, `write_video` and this part's `main()` write the score onto a copy of the video. The notebook does not run them.

### Part 4: where was the model looking? (AI-assisted)

**Grad-CAM** makes a heat map of what pushed the score towards shoplifting.

- `grad_cam` saves the output of `layer4`, computes how the shoplifting score would change if each of its channels changed (the gradient), weights the channels by that, keeps only positive values, stretches the result to the clip's size, and scales it to 0-1.
- `overlay` puts 8 frames on top and the same frames with colour below. Red means more influence.
- `best_window` finds the most suspicious window.

How to read it honestly: the map is coarse (`layer4` sees only a 7 x 7 grid), and it is scaled within each clip, so even a normal video has red areas. It shows **where**, not **why**, and it is not proof that the model found a theft.

Set `SCORE_VIDEO = True` to draw the timeline and the heat map for one validation theft video.

**You might be asked**

- *Why was the test run only once?* If we adjusted things after seeing it, it would become another validation set.
- *Why were 4 thefts missed?* The threshold is strict, 0.70. Their probabilities were 0.12, 0.29, 0.44 and 0.62.

---

## Limits of the project

- The videos are staged in one place, and the same people and scenes recur across sets. The numbers say nothing about a real shop or another camera.
- There are few videos: 127 to train, 28 to validate, 27 to test.
- On videos we recorded ourselves, no model worked reliably.
- Probabilities are not calibrated. 0.70 does not mean "70% sure".
- The system should suggest a moment for a person to check. It must not accuse anyone by itself.

## Word list

| Word | Meaning |
| --- | --- |
| tensor | a block of numbers with several dimensions |
| clip, window | a 2-second piece of a video |
| feature | a number the network computes to describe its input |
| head | the last layer, which gives the answer |
| frozen | not changed by training |
| fine-tuning | carefully training some pretrained layers |
| epoch | one pass over all training videos |
| batch | the videos used for one adjustment |
| loss | a number for how wrong the model is |
| optimizer | the rule that adjusts the weights |
| checkpoint | a saved copy of the trained weights |
| threshold | the probability at which we flag a video |
| leakage | test information reaching the training |
| baseline | a simpler model to compare against |
