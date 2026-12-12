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
| `experiments.csv` | one row per training run |

## Rules
- One branch per task, merged by pull request after a teammate reviews it.
- Never commit videos or model weights.
- Split by source video/scene; do not change the split once agreed.
- Do not touch the test set until week 7.
