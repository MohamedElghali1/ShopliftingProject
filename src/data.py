"""Read fixed dataset splits and prepare RGB clips for R3D-18."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


NUM_FRAMES = 16
RESIZE_HEIGHT = 128
RESIZE_WIDTH = 171
CROP_SIZE = 112
R3D_MEAN = (0.43216, 0.394666, 0.37645)
R3D_STD = (0.22803, 0.22145, 0.216989)


@dataclass(frozen=True)
class Clip:
    """Describe a source video, its half-open frame interval, and its label."""

    path: Path
    start_frame: int
    end_frame: int
    label: int


def read_positive_windows(path: Path) -> dict[str, list[tuple[float, float]]]:
    """Read reviewed clip intervals in seconds, skipping blank template rows."""
    windows = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["path", "start_seconds", "end_seconds"]:
            raise ValueError(f"expected columns path,start_seconds,end_seconds in {path}")
        for row in reader:
            if None in row or None in row.values() or not row["path"].strip():
                raise ValueError(f"invalid positive window on row {reader.line_num} in {path}")
            start, end = row["start_seconds"].strip(), row["end_seconds"].strip()
            if not start and not end:
                continue
            try:
                start_seconds, end_seconds = float(start), float(end)
            except ValueError as error:
                raise ValueError(f"expected two times on row {reader.line_num} in {path}") from error
            if not (isfinite(start_seconds) and isfinite(end_seconds) and 0 <= start_seconds < end_seconds):
                raise ValueError(f"expected 0 <= start < end on row {reader.line_num} in {path}")
            window = (start_seconds, end_seconds)
            if window in windows[row["path"]]:
                raise ValueError(f"duplicate positive window on row {reader.line_num} in {path}")
            windows[row["path"]].append(window)
    return dict(windows)


def video_metadata(path: Path) -> tuple[float, int]:
    """Read frames per second and the declared count for clip indexing."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"could not open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not (isfinite(fps) and fps > 0 and isfinite(frame_count) and frame_count >= 1):
            raise ValueError(f"invalid frame rate or frame count: {path}")
        return fps, int(frame_count)
    finally:
        capture.release()


def read_rgb_clip(clip: Clip) -> np.ndarray:
    """Sample 16 RGB frames and resize them to (16, 128, 171, 3)."""
    if not 0 <= clip.start_frame < clip.end_frame:
        raise ValueError(f"invalid frame interval for {clip.path}")
    indices = np.rint(np.linspace(clip.start_frame, clip.end_frame - 1, NUM_FRAMES)).astype(int)
    targets, repeats = np.unique(indices, return_counts=True)
    capture = cv2.VideoCapture(str(clip.path))
    try:
        if not capture.isOpened():
            raise ValueError(f"could not open video: {clip.path}")
        if clip.start_frame and not capture.set(cv2.CAP_PROP_POS_FRAMES, clip.start_frame):
            raise ValueError(f"could not seek to frame {clip.start_frame} in {clip.path}")

        frames = []
        current = clip.start_frame - 1
        for index, times in zip(targets, repeats):
            while current < index:
                ok, frame = capture.read()
                current += 1
                if not ok or frame is None:
                    raise ValueError(f"could not decode frame {current} in {clip.path}")
            resized = cv2.resize(frame, (RESIZE_WIDTH, RESIZE_HEIGHT), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            frames.extend([rgb] * times)
        return np.stack(frames)
    finally:
        capture.release()


def preprocess_clip(frames: np.ndarray, training: bool = False) -> torch.Tensor:
    """Apply one spatial transform per clip and return (3, 16, 112, 112)."""
    max_top, max_left = RESIZE_HEIGHT - CROP_SIZE, RESIZE_WIDTH - CROP_SIZE
    if training:
        top = torch.randint(max_top + 1, ()).item()
        left = torch.randint(max_left + 1, ()).item()
    else:
        top, left = max_top // 2, max_left // 2
    frames = frames[:, top:top + CROP_SIZE, left:left + CROP_SIZE]
    if training and torch.rand(()).item() < 0.5:
        frames = frames[:, :, ::-1]

    tensor = torch.from_numpy(np.ascontiguousarray(frames)).permute(3, 0, 1, 2).float().div_(255)
    mean = tensor.new_tensor(R3D_MEAN).view(3, 1, 1, 1)
    std = tensor.new_tensor(R3D_STD).view(3, 1, 1, 1)
    return (tensor - mean) / std


class VideoClipDataset(Dataset):
    """Build clip intervals within a fixed source split and load them on demand."""

    def __init__(
        self,
        data_root: Path,
        split_csv: Path,
        positive_windows_csv: Path | None = None,
        training: bool = False,
        normal_clip_seconds: float = 2.0,
        video_labels_only: bool = False,
    ):
        """Index reviewed clips, or cover entire videos for video-level supervision."""
        root = Path(data_root).resolve()
        if not isfinite(normal_clip_seconds) or normal_clip_seconds <= 0:
            raise ValueError("normal_clip_seconds must be finite and positive")
        if video_labels_only and positive_windows_csv:
            raise ValueError("provide a timing sheet only for clip-level supervision")
        annotations = read_positive_windows(Path(positive_windows_csv)) if positive_windows_csv else {}
        sources = {}
        with Path(split_csv).open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != ["path", "label", "group"]:
                raise ValueError(f"expected columns path,label,group in {split_csv}")
            for row in reader:
                if None in row or None in row.values() or not row["path"] or row["label"] not in {"0", "1"}:
                    raise ValueError(f"invalid source on row {reader.line_num} in {split_csv}")
                if row["path"] in sources:
                    raise ValueError(f"duplicate source video: {row['path']}")
                sources[row["path"]] = int(row["label"])

        missing = [path for path, label in sources.items() if label == 1 and path not in annotations]
        if missing and not video_labels_only:
            raise ValueError(f"{len(missing)} positive source videos need reviewed windows (first: {missing[0]})")

        self.training = training
        self.clips = []
        for name, label in sources.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"source path is outside the data root: {name}")
            fps, count = video_metadata(path)
            if label == 0 or video_labels_only:
                if name in annotations:
                    raise ValueError(f"positive window assigned to a Normal source: {name}")
                length = max(1, round(min(normal_clip_seconds, count / fps) * fps))
                starts = list(range(0, count - length + 1, length))
                if video_labels_only and starts[-1] + length < count:
                    starts.append(count - length)
                self.clips.extend(Clip(path, start, start + length, label) for start in starts)
            else:
                for start, end in annotations[name]:
                    if end > (count + 0.5) / fps:
                        raise ValueError(f"positive window {start:g}–{end:g}s is outside {name}")
                    first, stop = round(start * fps), round(end * fps)
                    if not 0 <= first < stop <= count:
                        raise ValueError(f"positive window {start:g}–{end:g}s is outside {name} or empty")
                    self.clips.append(Clip(path, first, stop, label))
        if not self.clips:
            raise ValueError(f"no clips in {split_csv}")

    def __len__(self) -> int:
        """Return the number of clip intervals in this split."""
        return len(self.clips)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Return a normalized R3D-18 input tensor and the binary clip label."""
        clip = self.clips[index]
        return preprocess_clip(read_rgb_clip(clip), self.training), clip.label
