"""Inventory labeled videos and check their frames with OpenCV."""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from statistics import median

import cv2


CLASS_NAMES = {"normal": "Normal", "shoplifting": "Shoplifting"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}


@dataclass
class VideoInfo:
    """Keep one video's relative path, class, and measured properties."""

    path: Path
    label: str
    frames: int = 0
    resolution: tuple[int, int] | None = None
    fps: float | None = None
    issues: list[str] = field(default_factory=list)


def inspect_video(data_root: Path, path: Path, label: str) -> VideoInfo:
    """Decode a video and compare the readable frame count with its metadata."""
    info = VideoInfo(path.relative_to(data_root), label)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            info.issues.append("could not open")
            return info

        fps = capture.get(cv2.CAP_PROP_FPS)
        if isfinite(fps) and fps > 0:
            info.fps = fps
        else:
            info.issues.append("frame rate unavailable")

        expected_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        try:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                if info.frames == 0:
                    height, width = frame.shape[:2]
                    info.resolution = (width, height)
                info.frames += 1
        except cv2.error as error:
            info.issues.append(f"OpenCV decoding error ({error.code})")

        if info.frames == 0:
            info.issues.append("no frames decoded")
        elif not isfinite(expected_frames) or expected_frames <= 0:
            info.issues.append("declared frame count unavailable")
        elif info.frames != expected_frames:
            info.issues.append(
                f"decoded {info.frames} frames, container reports {expected_frames:g}"
            )
        return info
    finally:
        capture.release()


def print_summary(videos: list[VideoInfo]) -> None:
    """Print class counts, duration estimates, recording formats, and issues."""
    print(f"Video files: {len(videos)}")
    for label in CLASS_NAMES.values():
        clips = [video for video in videos if video.label == label]
        durations = sorted(
            video.frames / video.fps
            for video in clips
            if video.fps is not None and not video.issues
        )
        print(f"{label}: {len(clips)}")
        if durations:
            print(
                f"  Duration (seconds, n={len(durations)}): min {durations[0]:.2f}, "
                f"median {median(durations):.2f}, max {durations[-1]:.2f}, "
                f"total {sum(durations):.2f}"
            )

    formats = Counter((video.resolution, video.fps) for video in videos)
    print("Recording formats (first decoded frame and reported fps):")
    for (resolution, fps), count in formats.most_common():
        dimensions = f"{resolution[0]}x{resolution[1]}" if resolution else "unknown size"
        rate = f"{fps:.6g} fps" if fps is not None else "unknown fps"
        print(f"  {dimensions} at {rate}: {count}")

    flagged = [video for video in videos if video.issues]
    print(f"Files flagged (decoding or metadata): {len(flagged)}")
    for video in flagged:
        print(f"  {video.path.as_posix()}: {', '.join(video.issues)}")


def find_labeled_videos(data_root: Path) -> list[tuple[Path, str]]:
    """Find videos under one recognized class folder and return their labels."""
    if not data_root.is_dir():
        raise ValueError(f"data directory does not exist: {data_root}")

    labeled_paths = []
    for path in sorted(data_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        relative_path = path.relative_to(data_root)
        labels = {
            CLASS_NAMES[part.lower()]
            for part in relative_path.parts[:-1]
            if part.lower() in CLASS_NAMES
        }
        if len(labels) != 1:
            raise ValueError(f"expected one class directory for {relative_path.as_posix()}")
        labeled_paths.append((path, labels.pop()))

    if not labeled_paths:
        raise ValueError(f"no videos found in {data_root}; extract Dataset.zip first")

    return labeled_paths


def main() -> None:
    """Parse the data root, audit the labeled videos, and print a summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=Path("data"),
        help="directory containing the class folders, directly or nested (default: data)",
    )
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    try:
        labeled_paths = find_labeled_videos(data_root)
    except ValueError as error:
        parser.error(str(error))
    print_summary([inspect_video(data_root, path, label) for path, label in labeled_paths])


if __name__ == "__main__":
    main()
