"""Score the held-out UCF videos with the old and the new model, decoding each clip once."""

import csv
import sys
from pathlib import Path

import torch

REPO = Path.cwd()
sys.path.insert(0, str(REPO))

from src import data  # noqa: E402
from src.mil import clip_scores  # noqa: E402
from src.model import load_trained_model  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
models = {
    "old": load_trained_model(REPO / "data/mil-r3d18-stage2/best.pt", device),
    "new": load_trained_model(REPO / "data/ucf-run/stage2/best.pt", device),
}
rows = data.read_split(REPO / "data/ucf-run/splits/ucf_test.csv")
results = []
for number, row in enumerate(rows, start=1):
    path = REPO / "data" / row["path"]
    fps, windows = data.clip_windows(path)
    scores = {name: [] for name in models}
    for first in range(0, len(windows), 4):
        clips = torch.stack([data.preprocess_clip(data.read_frames(path, start, end))
                             for start, end in windows[first:first + 4]]).to(device)
        with torch.no_grad():
            for name, (model, _) in models.items():
                scores[name] += clip_scores(model, clips).sigmoid().tolist()
    result = {"path": row["path"], "label": int(row["label"]), "windows": len(windows)}
    for name, (_, threshold) in models.items():
        best = max(range(len(windows)), key=scores[name].__getitem__)
        result[f"{name}_score"] = round(scores[name][best], 4)
        result[f"{name}_at_seconds"] = round(windows[best][0] / fps, 1)
        result[f"{name}_flagged"] = int(scores[name][best] >= threshold - 1e-4)
        result[f"{name}_windows_flagged"] = sum(s >= threshold - 1e-4 for s in scores[name])
    results.append(result)
    print(number, len(rows), result, flush=True)

output = REPO / "data/demo-ucf"
output.mkdir(parents=True, exist_ok=True)
with open(output / "scores.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
for name, (_, threshold) in models.items():
    for label in (1, 0):
        group = [r for r in results if r["label"] == label]
        print(name, f"threshold {threshold:.4f}", "shoplifting" if label else "normal",
              "flagged", sum(r[f"{name}_flagged"] for r in group), "of", len(group))
