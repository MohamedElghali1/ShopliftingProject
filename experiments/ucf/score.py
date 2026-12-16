"""Score the held-out UCF videos with the old and the new model."""

import csv
import sys
from pathlib import Path

import torch

REPO = Path.cwd()
sys.path.insert(0, str(REPO))  # so that "src" can be imported

from src import data  # noqa: E402
from src.mil import clip_scores  # noqa: E402
from src.model import load_trained_model  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
models = {  # each entry is (model, threshold)
    "old": load_trained_model(REPO / "data/mil-r3d18-stage2/best.pt", device),
    "new": load_trained_model(REPO / "data/ucf-run/stage2/best.pt", device),
}

results = []
for row in data.read_split(REPO / "data/ucf-run/splits/ucf_test.csv"):
    path = REPO / "data" / row["path"]
    fps, windows = data.clip_windows(path)

    # Read every clip once and give it to both models.
    scores = {name: [] for name in models}
    for first in range(0, len(windows), 4):
        clips = torch.stack([data.preprocess_clip(data.read_frames(path, start, end))
                             for start, end in windows[first:first + 4]]).to(device)
        with torch.no_grad():
            for name, (model, _) in models.items():
                scores[name] += clip_scores(model, clips).sigmoid().tolist()

    result = {"path": row["path"], "label": int(row["label"]), "windows": len(windows)}
    for name, (_, threshold) in models.items():
        best = max(range(len(windows)), key=scores[name].__getitem__)  # most suspicious clip
        limit = threshold - 1e-4  # small margin for rounding differences
        result[f"{name}_score"] = round(scores[name][best], 4)
        result[f"{name}_at_seconds"] = round(windows[best][0] / fps, 1)
        result[f"{name}_flagged"] = int(scores[name][best] >= limit)
        result[f"{name}_windows_flagged"] = sum(score >= limit for score in scores[name])
    results.append(result)
    print(result, flush=True)

output = REPO / "data/demo-ucf"
output.mkdir(parents=True, exist_ok=True)
with open(output / "scores.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)

for name, (_, threshold) in models.items():
    for label, kind in ((1, "shoplifting"), (0, "normal")):
        group = [result for result in results if result["label"] == label]
        flagged = sum(result[f"{name}_flagged"] for result in group)
        print(f"{name} (threshold {threshold:.4f}): flagged {flagged} of {len(group)} {kind} videos")
