"""Slide a two-second window over a video and show the score over time."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # draw into files, without opening a window
import matplotlib.pyplot as plt
import torch

from .data import CLIP_SECONDS, preprocess_clip, read_frames
from .mil import clip_scores
from .model import load_trained_model

# The threshold equals one validation video's score, so allow for tiny rounding
# differences between a CPU and a GPU.
TOLERANCE = 1e-4


def sliding_windows(frame_count, fps, stride_seconds):
    """Return overlapping (start_frame, end_frame) windows that reach the last frame."""
    length = min(round(CLIP_SECONDS * fps), frame_count)
    step = max(1, round(stride_seconds * fps))
    starts = list(range(0, frame_count - length + 1, step))
    if starts[-1] + length < frame_count:
        starts.append(frame_count - length)
    return [(start, start + length) for start in starts]


def score_windows(model, path, windows, device):
    """Return the shoplifting probability of every window."""
    probabilities = []
    for start, end in windows:
        clip = preprocess_clip(read_frames(path, start, end)).unsqueeze(0).to(device)
        with torch.no_grad():
            probabilities.append(clip_scores(model, clip).sigmoid().item())
    return probabilities


def frame_scores(frame_count, windows, probabilities):
    """Give each frame the highest score of the windows that contain it."""
    scores = [0.0] * frame_count
    for (start, end), probability in zip(windows, probabilities):
        for frame in range(start, end):
            scores[frame] = max(scores[frame], probability)
    return scores


def write_video(source, target, scores, threshold, fps):
    """Copy the video and draw each frame's score on it."""
    capture = cv2.VideoCapture(str(source))
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for score in scores:
        ok, frame = capture.read()
        if not ok:
            break
        flagged = score >= threshold - TOLERANCE
        color = (0, 0, 255) if flagged else (0, 200, 0)  # OpenCV order: blue, green, red
        text = f"{'REVIEW' if flagged else 'ok'}  {score:.2f}"
        cv2.rectangle(frame, (0, 0), (int(size[0] * score), 12), color, -1)
        cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        writer.write(frame)
    capture.release()
    writer.release()


def plot_timeline(times, probabilities, threshold, path):
    """Draw each window's probability at the middle of the window."""
    plt.figure(figsize=(8, 3))
    plt.plot(times, probabilities, marker="o")
    plt.axhline(threshold, color="black", linestyle="--", label=f"threshold {threshold:.3f}")
    plt.ylim(0, 1)
    plt.xlabel("seconds")
    plt.ylabel("probability")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    """Score one video and save a marked copy, a plot and a table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("data/mil-r3d18/best.pt"))
    parser.add_argument("--stride", type=float, default=1.0, help="seconds between windows")
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if fps <= 0 or frame_count <= 0:
        raise SystemExit(f"could not read video: {args.video}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, threshold = load_trained_model(args.checkpoint, device)
    windows = sliding_windows(frame_count, fps, args.stride)
    probabilities = score_windows(model, args.video, windows, device)

    args.output.mkdir(parents=True, exist_ok=True)
    name = args.video.stem
    with open(args.output / f"{name}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["start_seconds", "end_seconds", "probability"])
        for (start, end), probability in zip(windows, probabilities):
            writer.writerow([start / fps, end / fps, probability])
    times = [(start + end) / 2 / fps for start, end in windows]
    plot_timeline(times, probabilities, threshold, args.output / f"{name}.png")
    scores = frame_scores(frame_count, windows, probabilities)
    write_video(args.video, args.output / f"{name}.mp4", scores, threshold, fps)

    verdict = "flag for review" if max(probabilities) >= threshold - TOLERANCE else "not flagged"
    print(f"{args.video.name}: highest probability {max(probabilities):.4f} "
          f"(threshold {threshold:.4f}) -> {verdict}")
    print(f"Saved {name}.mp4, {name}.png and {name}.csv in {args.output}")


if __name__ == "__main__":
    main()
