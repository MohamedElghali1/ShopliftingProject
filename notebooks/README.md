# Notebooks

Each notebook runs one part of the project step by step. The code itself lives in
[`src/`](../src/), so there is only one copy to study. Every line is explained in
the [code guide](../docs/CODE_GUIDE.md).

| Notebook | What it does |
| --- | --- |
| [01 - Inspect](01_inspect_data.ipynb) | Check the raw videos |
| [02 - Splits](02_make_splits.ipynb) | Check the train, validation and test lists |
| [03 - Data](03_data.ipynb) | Load one clip and show its 16 frames |
| [04 - Model](04_model.ipynb) | Build R3D-18 and check its shapes |
| [05 - MIL](05_mil.ipynb) | See max pooling on a small example |
| [06 - Train](06_train.ipynb) | Train on made-up data, or on the real dataset |
| [07 - Evaluate](07_evaluate.ipynb) | Understand the metrics and score a saved model |
| [08 - Tests](08_tests.ipynb) | Run all the tests |
| [09 - Fine-tune on Kaggle](09_finetune_kaggle.ipynb) | Train and resume R3D-18 Stage 2 on a GPU |
| [10 - Results and score plot](10_analysis_demo.ipynb) | See the test result, the mistakes, one video's score over time and Grad-CAM |
| [11 - Fine-tune layer4](11_finetune.ipynb) | Unfreeze `layer4` and train Stage 2 on your computer |

## Run them

Do the [project setup](../README.md#local-setup-on-windows) first, then open a
notebook in VS Code with the `.venv` kernel, or start JupyterLab:

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab
```

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Run the cells from top to bottom. Slow steps are switched off; set the switch at
the top of the cell to `True` to run them.

In notebooks 06 and 07, use `MODEL = "r3d18"` for the video encoder or
`MODEL = "resnet18"` for the 2D baseline. Select the same model in both
notebooks. Each model has a separate output folder under `data/notebooks/`.

On Kaggle, copy the whole repository to `/kaggle/working/ShopliftingProject`,
attach the dataset, and turn internet on for the first download of the weights.

## Phase 6 on Kaggle

Open [notebook 09](09_finetune_kaggle.ipynb) in a private Kaggle notebook with
GPU and internet enabled. Attach the MNNIT v1 dataset and the Stage 1 head as
private inputs. The notebook finds `Dataset/` or `Dataset.zip` and `stage1.pt`
under `/kaggle/input`. Add a Kaggle secret named `GITHUB_TOKEN` that can read
the private project repository and grant the notebook access to it.

Set `RUN_STAGE2 = True` and run the notebook in order. The last cell calls
`src.finetune` with the mounted input paths and writes its outputs under
`/kaggle/working/stage2`.

Save a completed Kaggle run so its output files are available in a later
session. For a long run, use a smaller total `EPOCHS` limit for the first
saved run. Attach that saved run's outputs, set `RESUME = True`, and raise the
total `EPOCHS` limit. The notebook copies `latest.pt` and `best.pt` into its
working folder and starts from the next epoch.
