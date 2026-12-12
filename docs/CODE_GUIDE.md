# Code guide

## Pipeline

```mermaid
flowchart LR
    A[Dataset videos] --> B[Inspect videos and assign group-based splits]
    B --> C[Decode and preprocess 16 frames in src/data.py]
    C --> D[Score the clip with R3D-18 in src/model.py]
    D --> E[Train and save a checkpoint in src/train.py]
    D --> F[Measure performance in src/evaluate.py]
```

Phase 0 sets up the Python environment. The model builder is implemented.
The data, training and evaluation files contain plans for later phases.

## Repository files

| File or directory | Purpose and use |
| --- | --- |
| `requirements.txt` | Uses package names such as `pandas` and `pytest` so everyone can install the project dependencies with the commands in the README. |
| `src/data.py` | Will read the split CSVs, decode frames and return a `(3, 16, 112, 112)` clip with a label such as `1` for shoplifting. |
| `src/model.py` | Import `build_model` to construct R3D-18 with a trainable classification head. The example below prints the head. |
| `src/train.py` | Will train and validate the model and save the checkpoint with the best validation F1. |
| `src/evaluate.py` | Will calculate shoplifting precision, recall and F1, the confusion matrix and ROC-AUC. |
| `splits/README.md` | Describes the CSV format `path,label,group`. Each group belongs to one split. |
| `experiments.csv` | Records the model, settings, validation F1 and notes for each training run. It currently contains the header. |
| `notebooks/` | Will hold the Kaggle training notebook. |
| `README.md` | Gives the environment setup, dataset source and repository rules. |
| `docs/MASTER_PROMPT.md` | Defines the technical specification and the review gate for each phase. |
| `docs/plan.md` | Lists the weekly work for the three team members. |
| `.gitignore` | Keeps local items such as videos, weights and `.venv/` out of Git. |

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
