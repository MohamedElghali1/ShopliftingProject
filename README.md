# ShopliftingProject

Shoplifting detection from video clips by fine-tuning R3D-18 (PyTorch). University AI course project.

Dataset: [MNNIT Shoplifting Dataset, version 1](https://data.mendeley.com/datasets/r3yjf35hzr/1) (CC BY 4.0, M. A. Ansari and D. K. Singh).

## Layout
| Path | Contents |
|---|---|
| `src/` | data loading, model, training, evaluation |
| `notebooks/` | Kaggle/Colab notebooks that import from `src/` |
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

## Prepare grouped splits

Fill in the blank group IDs in [`splits/groups.csv`](splits/groups.csv) using
the [annotation instructions](splits/README.md). Then run
`python -m src.make_splits --data-root data` in the project environment.

## Rules
- One branch per task, merged by pull request after a teammate reviews it.
- Never commit videos or model weights.
- Split by source video/scene; do not change the split once agreed.
- Run the test set once, after the team confirms the final model and threshold.
