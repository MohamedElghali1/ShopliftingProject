"""Count the videos and check that every frame can be read."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import cv2


def inspect_video(path):
    """Read a whole video and return its label, size, frame rate and length."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    size = None
    frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        size = (frame.shape[1], frame.shape[0])  # (width, height)
        frames += 1
    capture.release()

    return {
        "path": path,
        "label": path.parent.name,  # the folder is the label: Normal or Shoplifting
        "size": size,
        "fps": fps,
        "seconds": frames / fps if fps > 0 else 0,
        "broken": frames == 0 or fps <= 0 or frames != declared_frames,
    }


def print_summary(videos):
    """Print counts, durations, video formats and any broken files."""
    print(f"Video files: {len(videos)}")
    for label in ("Normal", "Shoplifting"):
        durations = [v["seconds"] for v in videos if v["label"] == label and not v["broken"]]
        print(f"{label}: {sum(v['label'] == label for v in videos)}")
        if durations:
            print(
                f"  seconds: min {min(durations):.2f}, median {median(durations):.2f}, "
                f"max {max(durations):.2f}, total {sum(durations):.2f}"
            )

    print("Formats (width x height, fps): number of videos")
    for (size, fps), count in Counter((v["size"], v["fps"]) for v in videos).most_common():
        print(f"  {size} at {fps:g}: {count}")

    broken = [v["path"] for v in videos if v["broken"]]
    print(f"Broken files: {len(broken)}")
    for path in broken:
        print(f"  {path}")


def main():
    """Find the .mp4 files under the data folder and summarize them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    paths = sorted(args.data_root.rglob("*.mp4"))
    if not paths:
        parser.error(f"no videos found in {args.data_root}; extract Dataset.zip first")
    print_summary([inspect_video(path) for path in paths])


if __name__ == "__main__":
    main()
