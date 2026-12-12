# ShopliftingProject

Shoplifting detection from video clips by fine-tuning R3D-18 (PyTorch). University AI course project.

Dataset: [MNNIT Shoplifting Dataset, version 1](https://data.mendeley.com/datasets/r3yjf35hzr/1) (CC BY 4.0, M. A. Ansari and D. K. Singh).

## Layout
| Path | Contents |
|---|---|
| `src/` | data loading, model, training, evaluation |
| `notebooks/` | [Runnable Python notebooks](notebooks/README.md) with Markdown walkthroughs |
| `splits/` | the fixed train/validation/test lists |
| `data/` | local videos (never committed) |
| `docs/plan.md` | weekly plan |
| `docs/MASTER_PROMPT.md` | project specification and phase checklist |
| `docs/CODE_GUIDE.md` | pipeline and Python code guide |
| `docs/data_report.md` | dataset inventory and decoding results |
| `experiments.csv` | one row per training run |

## Local setup on Windows

From the repository root in PowerShell, create a virtual environment and install
the dependencies. These commands install the CPU build of PyTorch for local
development.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import cv2, matplotlib, numpy, pandas, pytest, sklearn, torch, torchvision; print('Project dependencies imported')"
```

Download `Dataset.zip` in a browser from the dataset page above and keep the
archive outside the checkout. If you saved it in Downloads, verify it with
`Get-FileHash -Algorithm SHA256 "$env:USERPROFILE\Downloads\Dataset.zip"`.
Compare the hash with
`57657afeff84c44482327c46fdbb1f45b22e9f045bf44cdd31e368b07bebc93c`, then
extract the archive into `data/` at the repository root.

## Inspect the dataset

From the repository root, run the inspector after extracting the videos. It
decodes each file and prints class counts, duration estimates, recording formats,
and files with decoding or metadata issues.

```powershell
.\.venv\Scripts\python.exe -m src.inspect_data --data-root data
```

## Dataset splits

Use the fixed manifests in [`splits/`](splits/README.md). Each source video has
its own group ID, and every clip from that source belongs to the same split.

## Prepare clips

For the optional clip-supervised workflow, fill in the start and end times for
every Shoplifting source in
[`splits/positive_windows.csv`](splits/positive_windows.csv). Mark a roughly
two-second interval in which the theft is visible. Use decimal seconds from
the start of the source video. Add another row with the same path if the video
has a separate window that should also receive a positive label.

The loader samples 16 RGB frames per clip. It uses consecutive two-second
windows for Normal sources and only the reviewed intervals for Shoplifting
sources. See the [code guide](docs/CODE_GUIDE.md) for the loader example and
run `python -m pytest` in the project environment to check the preprocessing.

## Train and validate with video labels

The MIL workflow uses the existing video-level labels. It encodes two-second
windows with frozen R3D-18, fits a linear head, and uses the highest-scoring
window to classify each source video. The first run downloads Kinetics-400
weights if they are absent from the PyTorch cache.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) '.venv\torch-cache'
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.evaluate
```

The output folder `data/mil-r3d18/` contains cached features, `best.pt`,
`latest.pt`, `validation_metrics.json`, and `validation_windows.csv`. Resume
with `python -m src.train --resume --epochs 60` in the same environment and
with the same training settings. Run `python -m src.train --help` for options.

Check proposed validation timestamps in
[`splits/mil_validation_timestamps.csv`](splits/mil_validation_timestamps.csv)
in the original footage before using them to assess temporal localization.
The first run is summarized in the [MIL validation report](docs/mil_results.md).

## Rules
- One branch per task, merged by pull request after a teammate reviews it.
- Never commit videos or model weights.
- Keep all clips from a source video in its assigned split. Use the agreed manifests for every run.
- Run the test set once, after the team confirms the final model and threshold.
