"""Evaluate the MIL head at video level and export its top-scoring windows."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from torch import nn

from .mil import VideoBag, clip_scores, load_bags


@dataclass
class Prediction:
    """Store a video probability and the time interval that produced it."""

    path: str
    label: int
    probability: float
    start_seconds: float
    end_seconds: float


@torch.no_grad()
def predict_videos(head: nn.Linear, bags: list[VideoBag]) -> list[Prediction]:
    """Select each video's highest-scoring window and apply the sigmoid."""
    predictions = []
    for bag in bags:
        score, index = clip_scores(head, bag.features).max(dim=0)
        start, end = bag.windows[index.item()]
        predictions.append(Prediction(bag.path, bag.label, score.sigmoid().item(), start, end))
    return predictions


def choose_threshold(predictions: list[Prediction]) -> float:
    """Maximize F1 on validation, breaking ties toward a threshold of 0.5."""
    labels = [item.label for item in predictions]
    probabilities = [item.probability for item in predictions]
    if set(labels) != {0, 1}:
        raise ValueError("threshold selection needs both validation classes")
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0
    )
    best = thresholds[np.isclose(f1, f1.max(), atol=1e-12, rtol=0)]
    return float(best[np.abs(best - 0.5).argmin()])


def video_metrics(predictions: list[Prediction], threshold: float) -> dict:
    """Return positive-class metrics and a confusion matrix ordered [Normal, Shoplifting]."""
    labels = [item.label for item in predictions]
    probabilities = [item.probability for item in predictions]
    decisions = [score >= threshold for score in probabilities]
    return {
        "videos": len(labels),
        "shoplifting_videos": sum(labels),
        "threshold": threshold,
        "precision": float(precision_score(labels, decisions, zero_division=0)),
        "recall": float(recall_score(labels, decisions, zero_division=0)),
        "f1": float(f1_score(labels, decisions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)) if set(labels) == {0, 1} else None,
        "confusion_matrix": confusion_matrix(labels, decisions, labels=[0, 1]).tolist(),
    }


def write_validation(output: Path, predictions: list[Prediction], metrics: dict) -> None:
    """Save video metrics and each source's top time window for inspection."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "validation_windows.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["path", "label", "probability", "start_seconds", "end_seconds", "predicted_label"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for item in predictions:
            writer.writerow({**asdict(item), "predicted_label": int(item.probability >= metrics["threshold"])})


def main() -> None:
    """Reproduce validation metrics with a checkpoint's saved decision threshold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--val-csv", type=Path, default=Path("splits/val.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/mil-r3d18"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--clip-batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.clip_batch_size < 1:
        parser.error("threads and clip batch size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    torch.set_num_threads(args.threads)

    checkpoint = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    bags, _ = load_bags(
        args.data_root, args.val_csv, args.output / "val-features.pt",
        torch.device(args.device), args.clip_batch_size, settings["seed"],
        clip_seconds=settings["clip_seconds"],
    )
    head = nn.Linear(checkpoint["head"]["weight"].shape[1], 2)
    head.load_state_dict(checkpoint["head"])
    predictions = predict_videos(head, bags)
    metrics = video_metrics(predictions, checkpoint["threshold"])
    write_validation(args.output, predictions, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
