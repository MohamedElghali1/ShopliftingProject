# Project notebooks

Each source module has a notebook with its core Python definitions, Markdown
explanations, and a runnable example. The notebooks use editable cells for
settings. The scripts in [`src/`](../src/) remain the command-line entry points.
The final notebook runs the three existing test suites together.

| Notebook | What it covers |
| --- | --- |
| [01 · Inspect source videos](01_inspect_data.ipynb) | Discover videos and audit frame decoding, duration, resolution, and frame rate. |
| [02 · Create grouped splits](02_make_splits.ipynb) | Reproduce the fixed assignments and verify that sources and groups stay disjoint. |
| [03 · Load and preprocess clips](03_data.ipynb) | Decode a Normal clip, normalize its tensor, and display its 16 RGB frames. |
| [04 · Build R3D-18](04_model.ipynb) | Load the pretrained encoder, inspect the trainable layer, and check the input and output shapes. |
| [05 · Pool scores with MIL](05_mil.ipynb) | Build video bags of clip features and work through max pooling. |
| [06 · Train the MIL head](06_train.ipynb) | Train on eight synthetic bags or run and resume a full training experiment. |
| [07 · Evaluate video predictions](07_evaluate.ipynb) | Read metrics and optionally evaluate a saved run on the fixed validation split. |
| [08 · Run the project tests](08_tests.ipynb) | Run the split, clip loading, and MIL tests. |

## Open locally

Follow the [project setup](../README.md#local-setup-on-windows) to install the
dependencies and extract the dataset. Use the project's `.venv` as the Python
kernel in VS Code or Jupyter. If you need a local JupyterLab installation, run
these commands from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab
.\.venv\Scripts\python.exe -m jupyterlab
```

Open a notebook and run its cells from top to bottom. The inspection notebook
starts with two files per class. The MIL notebooks start with small examples
and have switches for feature extraction, real training, and saved-checkpoint
evaluation. Notebook training writes under `data/notebooks/mil-r3d18/` by
default. The evaluation notebook can also use the previous CLI run in
`data/mil-r3d18/` when it is available locally.

## Open on Kaggle

Make the full repository available to the notebook, for example at
`/kaggle/working/ShopliftingProject`. Attach the extracted MNNIT v1 dataset as
a private input. The setup cell searches `/kaggle/input` for the `Dataset`
directory containing both class folders. Enable internet for the initial
Kinetics-400 weights download if the weights are absent from the cache. The
training notebook uses CUDA for feature extraction when available and writes to
`/kaggle/working/shoplifting-mil/`.

Keep the checkpoint and feature files if you plan to resume. Use the fixed
validation split for model and threshold selection. The test run remains part
of the final project phase.
