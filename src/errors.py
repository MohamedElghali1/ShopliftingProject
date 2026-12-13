"""Show which validation videos the model got wrong, with figures."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # draw into files, without opening a window
import matplotlib.pyplot as plt
import numpy as np

from .data import read_frames


def read_results(results):
    """Read the rows and metrics saved by training or evaluation."""
    with open(results / "validation_windows.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    metrics = json.loads((results / "validation_metrics.json").read_text())
    return rows, metrics


def find_errors(rows):
    """Split the wrong rows into false alarms and missed thefts."""
    false_alarms = [r for r in rows if r["label"] == "0" and r["predicted_label"] == "1"]
    missed = [r for r in rows if r["label"] == "1" and r["predicted_label"] == "0"]
    return false_alarms, missed


def plot_scores(rows, threshold, path):
    """Draw every video's probability, split by its true label."""
    plt.figure(figsize=(7, 3))
    for label, name in (("0", "Normal"), ("1", "Shoplifting")):
        values = [float(r["probability"]) for r in rows if r["label"] == label]
        plt.scatter(values, [name] * len(values), alpha=0.7)
    plt.axvline(threshold, color="black", linestyle="--", label=f"threshold {threshold:.3f}")
    plt.xlabel("predicted probability of shoplifting")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(matrix, path):
    """Draw the 2 x 2 table of true labels against predicted labels."""
    names = ["Normal", "Shoplifting"]
    plt.figure(figsize=(4, 3.5))
    plt.imshow(matrix, cmap="Blues", vmin=0)
    for row in range(2):
        for column in range(2):
            color = "white" if matrix[row][column] > np.max(matrix) / 2 else "black"
            plt.text(column, row, matrix[row][column], ha="center", va="center", color=color)
    plt.xticks([0, 1], names)
    plt.yticks([0, 1], names)
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_frames(row, data_root, path):
    """Save eight frames from the window that decided this video's score."""
    video = data_root / row["path"]
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    start = round(float(row["start_seconds"]) * fps)
    end = round(float(row["end_seconds"]) * fps)
    frames = read_frames(video, start, end)[::2]  # every second frame of the 16
    sheet = np.vstack([np.hstack(frames[:4]), np.hstack(frames[4:])])
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def main():
    """Print the mistakes and save the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("data/mil-r3d18"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows, metrics = read_results(args.results)
    plot_scores(rows, metrics["threshold"], args.output / "scores.png")
    plot_confusion(metrics["confusion_matrix"], args.output / "confusion.png")

    for name, errors in zip(("false_alarm", "missed"), find_errors(rows)):
        print(f"{name}: {len(errors)}")
        for number, row in enumerate(errors, start=1):
            print(f"  {number}. {row['path']}  probability={float(row['probability']):.4f}  "
                  f"window={float(row['start_seconds']):.1f}-{float(row['end_seconds']):.1f} s")
            save_frames(row, args.data_root, args.output / f"{name}_{number}.png")


if __name__ == "__main__":
    main()
