# Notebooks

Each notebook runs one part of the project step by step. Notebooks 01 to 08 and 10
show the code itself, copied from [`src/`](../src/). The scripts and tests still
use `src/`, so change both together; `tests/test_notebooks.py` checks that they match. Every line is explained in
the [code guide](../docs/CODE_GUIDE.md).

| Notebook | What it does |
| --- | --- |
| [01 - Inspect](01_inspect_data.ipynb) | Check the raw videos |
| [02 - Splits](02_make_splits.ipynb) | Check the train, validation and test lists |
| [03 - Data](03_data.ipynb) | Load one clip and show its 16 frames |
| [04 - Model](04_model.ipynb) | Build R3D-18 and check its shapes |
| [05 - MIL](05_mil.ipynb) | See max pooling on a small example |
| [06 - Train](06_train.ipynb) | Train on made-up data, or on the real dataset |
| [07 - Fine-tune layer4](07_finetune.ipynb) | Unfreeze `layer4` and train Stage 2 on your computer |
| [08 - Evaluate](08_evaluate.ipynb) | Understand the metrics and score a saved model |
| [09 - Tests](09_tests.ipynb) | Run all the tests |
| [10 - Results and score plot](10_analysis_demo.ipynb) | See the test result, the mistakes, one video's score over time and Grad-CAM |
| [11 - UCF-Crime experiment](11_ucf_experiment.ipynb) | Extra: add UCF-Crime videos and compare |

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

In notebooks 06 and 08, use `MODEL = "r3d18"` for the video encoder or
`MODEL = "resnet18"` for the 2D baseline. Select the same model in both
notebooks. Each model has a separate output folder under `data/notebooks/`.

On Kaggle, copy the whole repository to `/kaggle/working/ShopliftingProject`,
attach the dataset, and turn internet on for the first download of the weights.
