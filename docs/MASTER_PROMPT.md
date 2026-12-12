# Master prompt: shoplifting detection with R3D-18

**How to use (for the human):** clone the repo, download the dataset (section 3), open the repo in Codex and say:

> Read docs/MASTER_PROMPT.md and follow it. Start with Phase 0.

Everything below is addressed to Codex.

---

## 1. Your role
You are building a university AI course project with a team of three students. They must be able to explain every part of it, so write simple, readable code and document it as you go (section 8). Prefer a plain training loop over frameworks such as Lightning.

## 2. The concept
**Goal:** given a short video clip, predict `0 = normal` or `1 = shoplifting`, by fine-tuning R3D-18.

**Why R3D-18:** it is ResNet-18 with 3D convolutions. A 2D convolution looks across height and width; a 3D one also looks across time, so it can learn motion such as an item being put inside clothing. The weights come from Kinetics-400 action recognition (transfer learning), because our dataset is too small to train from scratch.

**Pipeline:** video → 16 frames → resize, crop, normalize → R3D-18 → 2 scores → probability of shoplifting.

**Out of scope:** detecting or tracking people, recognizing faces or identifying anyone.

## 3. Dataset
MNNIT Shoplifting Dataset, version 1: https://data.mendeley.com/datasets/r3yjf35hzr/1
- By Mohd. Aquib Ansari and Dushyant Kumar Singh. Licence CC BY 4.0 (credit them).
- One file, `Dataset.zip`, 760562047 bytes, SHA-256 `57657afeff84c44482327c46fdbb1f45b22e9f045bf44cdd31e368b07bebc93c`.
- Described as 640x480, 30 fps, classes Normal and Shoplifting, recorded in a university lab. The description also says a pre-processing step was required to clean video scenes.
- **Unknown:** folder layout, file names, number of videos, durations and who appears in which video. Inspect the data; do not assume.

Scripted download returned `403 Forbidden`. Do not try to get around it. Ask the human to download it in a browser.
- Local: unzip into `data/` (ignored by Git).
- Kaggle: a private dataset attached to the notebook. Find the videos by searching `/kaggle/input`; do not hard-code the path.

## 4. What is already in the repo
Read `README.md`, `docs/plan.md`, `splits/README.md` and `src/` first.
- `src/model.py` has `build_model()`: pretrained R3D-18, everything frozen, new 2-class head.
- `src/data.py`, `src/train.py` and `src/evaluate.py` contain only TODO notes. Replace them with working code.

## 5. Technical specification
**Input:** `(batch, 3, 16, 112, 112)` = batch, channels, frames, height, width.

**Preprocessing**
- Read with OpenCV and convert BGR to RGB.
- 16 frames per clip. Resize to 128x171 (height x width), crop to 112x112.
- Scale to [0, 1], then normalize with mean `[0.43216, 0.394666, 0.37645]` and std `[0.22803, 0.22145, 0.216989]`.
- Train: random crop and horizontal flip, identical for every frame of a clip. Validation and test: center crop, no randomness.
- Clip sampling: decide after measuring durations. If videos are much longer than a few seconds, cut them into clips, make sure positive clips really contain the theft (ask the human to mark the times), and give all clips of a video the same split.
- The team approved an additional video-label-only MIL experiment. Cover both classes with two-second windows and use the largest clip log-odds as the video's log-odds. Train on source labels. Reserve reviewed timestamps for checking temporal localization and for the optional clip-supervised workflow.

**Splits** (`splits/train.csv`, `val.csv`, `test.csv`; columns `path,label,group`; `path` relative to the data root)
- About 70/15/15, both classes in each.
- For this project, the team chose one group per source video to evaluate on held-out incidents. Use the source path as the group ID and keep all clips from that video in one split.
- Actors, scenes and recording sessions may recur across splits. State this limit when reporting results on held-out incidents.
- If there are too few groups for a fixed validation set, propose grouped k-fold on train+validation and ask.
- Once committed, the splits do not change.

**Baseline:** ImageNet-pretrained 2D ResNet-18 on the same frames, averaging the scores over the frames. Use ImageNet normalization for it. It shows whether motion helps.

**Training R3D-18**
- Stage 1: train only `fc` (start around lr 1e-3).
- Stage 2: also unfreeze `layer4`, with a learning rate 10 times smaller.
- Keep frozen BatchNorm layers in `eval()` mode. `requires_grad = False` alone does not stop their running statistics from changing.
- AdamW, weight decay, cross-entropy; use class weights if the classes are imbalanced.
- Mixed precision on GPU, fixed random seeds, early stopping on validation F1.
- Save the best checkpoint and enough state to resume after a Kaggle session ends.
- Settings come from command-line arguments, not edits to the code.

**Evaluation**
- Precision, recall and F1 for the shoplifting class, confusion matrix, ROC-AUC, and the number of samples behind each.
- Report per video as well as per clip if videos are cut into clips.
- Choose the model and threshold on validation only. Run the test set once, at the end, after the humans confirm.

**Analysis and demo**
- Look at false positives and false negatives.
- Grad-CAM on `layer4` (its time resolution is only 2 steps, so say so).
- A sliding-window script: video in, video or plot with a score over time out.

## 6. Phases
Do one phase at a time. At the end of each, show what you ran and its output, update the documentation, and wait for the human.

| Phase | Work | Done when |
|---|---|---|
| 0 | Read the repo, set up the environment, add `pandas` and `pytest` to `requirements.txt` | You have summarized the plan and listed your questions |
| 1 | `src/inspect_data.py`: counts, durations, resolution, fps, broken files | A short data report is in `docs/data_report.md` |
| 2 | `src/make_splits.py` | Splits saved; a test proves no group or file is shared |
| 3 | `src/data.py` with tests on small generated videos | Tests pass; a saved image shows 16 real frames correctly coloured |
| 4 | `src/train.py`, `src/evaluate.py` | The model can overfit about 8 clips |
| 5 | 2D baseline | Validation metrics logged |
| 6 | R3D-18 stage 1, then stage 2; a Kaggle notebook in `notebooks/` | Both logged and compared with the baseline |
| 7 | Error analysis, Grad-CAM, demo | Figures and a working demo command |
| 8 | Final test run and final documentation | A fresh clone can reproduce the results by following `README.md` |

## 7. Working rules
- One branch and pull request per phase. Do not push to `main` or merge; a teammate reviews.
- Never commit videos, model weights, tokens or passwords. In Kaggle, keep any token in Kaggle Secrets.
- Add one row to `experiments.csv` per real training run.
- Never invent results, file names or numbers. If you did not run something, say so.
- If the humans have no GPU where you are working, test with tiny inputs and give them the exact notebook cells for full training. The pretrained weights need Internet enabled on Kaggle.
- Ask before changing the splits, the task definition or the dataset.

## 8. Documentation (required)
Write `docs/CODE_GUIDE.md` in plain English for students who are new to deep learning, and update it in the same commit as the code it describes. It contains:
1. **Overview:** a diagram of the pipeline and which file does each step.
2. **For every file:** its purpose, how to run it and an example of its output.
3. **For every function and class:** what goes in and out (with tensor shapes), how it works step by step including the non-obvious lines, why it is done this way, and what would break without it.
4. **Concepts:** 3D convolution, residual block, transfer learning, freezing, BatchNorm, loss, optimizer, learning rate, overfitting, data leakage, each metric and Grad-CAM, each tied to a line of this project.
5. **Common errors** and how to fix them.
6. **Questions an examiner might ask,** with answers.

Also add short docstrings in the code, and keep `README.md` current with setup and run commands.

## 9. Limits to state in the final report
The data is staged in a lab and the dataset is small, so results do not show how the model would work in a real shop. Discuss false accusations, bias and privacy. The system only flags clips for a person to review; it never decides that someone stole.
