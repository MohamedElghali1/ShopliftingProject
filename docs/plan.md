# Weekly plan (3 people, 8 weeks from 14 Dec 2026)

A = data, B = training, C = evaluation and demo. Put your names here.
Each week: a short meeting where everyone explains their part to the others.

| Week | Starts | A (data) | B (training) | C (evaluation, demo) | Done when |
|---|---|---|---|---|---|
| 1 | 14 Dec | Download v1, watch the videos, count per class | Set up Kaggle, run a GPU test | Learn the metrics | Everyone has the data and can explain 2D vs 3D convolution |
| 2 | 21 Dec | Group by scene/actor, make splits | Study ResNet and transfer learning | Write evaluate.py on fake predictions | Split committed |
| 3 | 28 Dec | Write data.py, view sample clips | Write train.py | Test data.py | One batch trains; a tiny set can be overfitted |
| 4 | 4 Jan | Frame-level data for the baseline | 2D ResNet-18 baseline | Evaluate the baseline | Baseline validation F1 logged |
| 5 | 11 Jan | Augmentation | R3D-18, head only | Compare with baseline | First R3D-18 result |
| 6 | 18 Jan | Try clip sampling options | Unfreeze layer4, tune | Error analysis, Grad-CAM | Best model chosen on validation |
| 7 | 25 Jan | Write data section | Write method section | Run the test set once, build sliding-window demo | Final numbers |
| 8 | 1 Feb | Report and slides | Report and slides | Demo and slides | Everyone can present any part |
