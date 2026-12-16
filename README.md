# ShopliftingProject

Shoplifting detection from video clips by fine-tuning R3D-18 (PyTorch). University AI course project.

Dataset: [MNNIT Shoplifting Dataset, version 1](https://data.mendeley.com/datasets/r3yjf35hzr/1) (CC BY 4.0, M. A. Ansari and D. K. Singh).

## Our two models

**The official model is fine-tuned R3D-18 trained on MNNIT.** It was chosen on validation
videos, before the test run (validation F1 0.929), following the project goal of
detecting shoplifting on the MNNIT dataset.

The second model is an experiment: the same network and training steps, with UCF-Crime
videos (real CCTV) added to the training data.

| Scored on | Official model | MNNIT + UCF model |
|---|---|---|
| MNNIT test (27 videos): thefts caught | 10 of 14 | 13 of 14 |
| MNNIT test: false alarms | 0 of 13 | 5 of 13 |
| MNNIT test: F1 / ROC-AUC | 0.833 / 0.879 | 0.812 / 0.879 |
| UCF held-out (42 videos): thefts caught | 4 of 10 | 8 of 10 |
| UCF held-out: false alarms | 3 of 32 | 3 of 32 |
| UCF held-out: F1 / ROC-AUC | 0.471 / 0.875 | 0.762 / 0.963 |

- The official model is better on MNNIT: higher F1 and no false alarms.
- The second model is much better on the UCF videos, so it is a direction for CCTV footage.
- The MNNIT test list had already been used once, so the second model's numbers on it are a
  report only. Claiming it is better would need new test videos.
- The lists are small, and a flag only means that a person should look.

More detail: [all four models](docs/model_comparison.md) and the
[experiment report](experiments/ucf/REPORT.md).

## Layout
| Path | Contents |
|---|---|
| `experiments/ucf/` | the second model: scripts, lists and report |
| `src/` | data loading, model, training, evaluation |
| `tests/` | small tests that run without the dataset |
| `notebooks/` | [notebooks](notebooks/README.md) that run the code step by step |
| `splits/` | the fixed train/validation/test lists |
| `data/` | local videos (never committed) |
| `docs/plan.md` | weekly plan |
| `docs/MASTER_PROMPT.md` | project specification and phase checklist |
| `docs/CODE_GUIDE.md` | every line of the code, explained |
| `docs/data_report.md` | dataset inventory and decoding results |
| `docs/test_results.md` | the final test result |
| `docs/model_comparison.md` | all four models on MNNIT and UCF-Crime |
| `docs/error_analysis.md` | mistakes, Grad-CAM, demo and the shared-footage problem |
| `experiments.csv` | one row per training run |

## Local setup on Windows

From the repository root in PowerShell, create a virtual environment and install
the dependencies. These commands install the CPU build of PyTorch for local
development. For an NVIDIA GPU, replace `whl/cpu` with `whl/cu128`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import cv2, matplotlib, numpy, pytest, sklearn, torch, torchvision; print('Project dependencies imported')"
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

Use the fixed manifests in [`splits/`](splits/README.md). Videos that share
footage have one group ID and belong to the same split.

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

The output folder `data/mil-r3d18/` contains the saved features, `best.pt`,
`validation_metrics.json`, and `validation_windows.csv`. Run
`python -m src.train --help` for the settings. If you replace the videos, delete
`train-features.pt` and `val-features.pt` so they are computed again.

To train and validate the 2D baseline, use the same PowerShell session and run
these commands.

```powershell
.\.venv\Scripts\python.exe -m src.train --model resnet18
.\.venv\Scripts\python.exe -m src.evaluate --model resnet18
```

The 2D model scores the same 16 frames individually with ImageNet ResNet-18.
It averages frame features before the linear head, which gives the same clip
score as averaging frame scores. Both runs use the same MIL loss, splits, and
threshold selection. The baseline saves its features and results in
`data/mil-resnet18/`.

## Fine-tune R3D-18

Stage 2 starts from the R3D-18 head saved by Stage 1. It trains `layer4` at
0.0001 and the head at 0.001. It keeps the video-level labels. The training
loop scores all clips in small batches, then computes gradients for the
highest-scoring clip. BatchNorm uses its saved statistics in both passes.

For GPU training, follow the [Kaggle notebook instructions](notebooks/README.md#phase-6-on-kaggle).
The equivalent local command uses the existing `data/mil-r3d18/best.pt`
checkpoint and selects CUDA when the installed PyTorch supports it.

```powershell
python -m src.finetune
```

The command writes `best.pt`, `latest.pt`, `validation_metrics.json` and
`validation_windows.csv` to `data/mil-r3d18-stage2/`. To continue from the
last saved epoch, pass `--resume` and a larger total epoch limit, for example
`python -m src.finetune --resume --epochs 16`.

## Error analysis and demo

```powershell
.\.venv\Scripts\python.exe -m src.errors --results data/mil-r3d18-stage2
.\.venv\Scripts\python.exe -m src.gradcam "data/Dataset/Normal/Normal (37).mp4" --checkpoint data/mil-r3d18-stage2/best.pt
.\.venv\Scripts\python.exe -m src.demo "data/Dataset/Shoplifting/Shoplifting (37).mp4" --checkpoint data/mil-r3d18-stage2/best.pt
.\.venv\Scripts\python.exe -m src.check_overlap
```

The [error analysis](docs/error_analysis.md) reports the results.

## Final test run

The test set was run once, with fine-tuned R3D-18: F1 0.833, precision 1.000,
recall 0.714 on 27 videos ([details](docs/test_results.md)). Do not use it to
tune anything. `--split val` rehearses the same code on validation.

```powershell
.\.venv\Scripts\python.exe -m src.final_run --checkpoint data/mil-r3d18-stage2/best.pt --split test
```

Run the tests from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Check proposed validation timestamps in
[`splits/mil_validation_timestamps.csv`](splits/mil_validation_timestamps.csv)
in the original footage before using them to assess temporal localization.
The [MIL validation report](docs/mil_results.md) compares both frozen models.

## Rules
- One branch per task, merged by pull request after a teammate reviews it.
- Never commit videos or model weights.
- Keep all clips from a source video in its assigned split. Use the agreed manifests for every run.
- Run the test set once, after the team confirms the final model and threshold.
