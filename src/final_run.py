"""Score the test videos once with the chosen model and its validation threshold."""

import argparse
import json
from pathlib import Path

import torch

from .data import clip_windows, read_split
from .demo import TOLERANCE, score_windows
from .evaluate import Prediction, video_metrics, write_results
from .model import load_trained_model


def run_split(checkpoint, split, data_root):
    """Score one split with a saved model. Refuse to overwrite an earlier run."""
    output = checkpoint.parent / f"final-{split}"
    if output.exists():
        raise SystemExit(f"{output} already exists. The test set is run once.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, threshold = load_trained_model(checkpoint, device)

    predictions = []
    for row in read_split(f"splits/{split}.csv"):
        path = data_root / row["path"]
        fps, windows = clip_windows(path)
        probabilities = score_windows(model, path, windows, device)
        best = max(range(len(windows)), key=probabilities.__getitem__)
        start, end = windows[best]
        predictions.append(Prediction(row["path"], int(row["label"]), probabilities[best],
                                      start / fps, end / fps))

    # The threshold comes from validation and is not tuned again.
    metrics = video_metrics(predictions, threshold - TOLERANCE)
    write_results(output, predictions, metrics, name=split)
    return metrics


def main():
    """Read the settings and report the result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True,
                        help="use val to rehearse; use test once, for the final number")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(json.dumps(run_split(args.checkpoint, args.split, args.data_root), indent=2))


if __name__ == "__main__":
    main()
