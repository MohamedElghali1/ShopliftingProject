"""Score videos with a trained model and report the metrics."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

from .mil import clip_scores, load_bags


@dataclass
class Prediction:
    """The result for one video, including the time window that decided it."""

    path: str
    label: int
    probability: float
    start_seconds: float
    end_seconds: float


def video_prediction(path, label, scores, windows):
    """Turn the highest clip score and its window into a video prediction."""
    score, index = scores.max(dim=0)
    start, end = windows[index.item()]
    return Prediction(path, label, score.sigmoid().item(), start, end)


@torch.no_grad()
def predict_videos(head, bags):
    """Score every video from its cached clip features."""
    return [video_prediction(bag.path, bag.label, clip_scores(head, bag.features), bag.windows)
            for bag in bags]


def choose_threshold(predictions):
    """Find the probability cut-off with the best F1. Ties go to the one nearest 0.5."""
    labels = [p.label for p in predictions]
    candidates = sorted({p.probability for p in predictions})

    def rank(threshold):
        decisions = [p.probability >= threshold for p in predictions]
        return round(f1_score(labels, decisions), 10), -abs(threshold - 0.5)

    return max(candidates, key=rank)


def video_metrics(predictions, threshold):
    """Compute the metrics for the shoplifting class at the given threshold."""
    labels = [p.label for p in predictions]
    probabilities = [p.probability for p in predictions]
    decisions = [probability >= threshold for probability in probabilities]
    return {
        "videos": len(labels),
        "shoplifting_videos": sum(labels),
        "threshold": threshold,
        "precision": float(precision_score(labels, decisions, zero_division=0)),
        "recall": float(recall_score(labels, decisions, zero_division=0)),
        "f1": float(f1_score(labels, decisions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, decisions, labels=[0, 1]).tolist(),
    }


def validation_result(predictions):
    """Return the validation metrics and loss used to pick the best epoch."""
    threshold = choose_threshold(predictions)
    loss = F.binary_cross_entropy(
        torch.tensor([p.probability for p in predictions]),
        torch.tensor([p.label for p in predictions], dtype=torch.float32),
    ).item()
    return video_metrics(predictions, threshold), loss


def write_results(output, predictions, metrics, name="validation"):
    """Save the metrics as JSON and one CSV row per video."""
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    with open(output / f"{name}_windows.csv", "w", newline="", encoding="utf-8") as file:
        columns = ["path", "label", "probability", "start_seconds", "end_seconds", "predicted_label"]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for p in predictions:
            predicted = int(p.probability >= metrics["threshold"])
            writer.writerow({**asdict(p), "predicted_label": predicted})


def main():
    """Score the validation videos again with the saved model and threshold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--model", choices=("r3d18", "resnet18"), default="r3d18")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.output = args.output or Path(f"data/mil-{args.model}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    best = torch.load(args.output / "best.pt", weights_only=True)
    bags = load_bags(
        args.data_root, Path("splits/val.csv"), args.output / "val-features.pt",
        device, best["settings"]["seed"],
        model_name=best["settings"].get("model", "r3d18"),
    )
    head = nn.Linear(bags[0].features.shape[1], 2)
    head.load_state_dict(best["head"])
    predictions = predict_videos(head, bags)
    metrics = video_metrics(predictions, best["threshold"])
    write_results(args.output, predictions, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
