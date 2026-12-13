"""Cut videos into short windows and turn each window into an R3D-18 input."""

import csv

import cv2
import numpy as np
import torch

CLIP_SECONDS = 2.0
NUM_FRAMES = 16
RESIZE_HEIGHT = 128
RESIZE_WIDTH = 171
CROP_SIZE = 112
R3D_MEAN = (0.43216, 0.394666, 0.37645)
R3D_STD = (0.22803, 0.22145, 0.216989)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_split(split_csv):
    """Return the rows of a split file. Each row has a path, a label and a group."""
    with open(split_csv, newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def clip_windows(video_path):
    """Return the video's frame rate and its list of (start_frame, end_frame) windows."""
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if fps <= 0 or frame_count <= 0:
        raise ValueError(f"could not read video: {video_path}")

    length = min(round(CLIP_SECONDS * fps), frame_count)
    starts = list(range(0, frame_count - length + 1, length))
    if starts[-1] + length < frame_count:
        starts.append(frame_count - length)  # one more window so the ending is not lost
    return fps, [(start, start + length) for start in starts]


def read_frames(video_path, start, end):
    """Read 16 evenly spaced frames from [start, end) as RGB, shape (16, 128, 171, 3)."""
    indices = np.linspace(start, end - 1, NUM_FRAMES).round().astype(int)
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)

    frames = []
    current = start - 1
    for index in indices:
        while current < index:
            ok, frame = capture.read()
            current += 1
            if not ok:
                capture.release()
                raise ValueError(f"could not read frame {current} of {video_path}")
        resized = cv2.resize(frame, (RESIZE_WIDTH, RESIZE_HEIGHT))
        frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))

    capture.release()
    return np.stack(frames)


def preprocess_clip(frames, training=False, model_name="r3d18"):
    """Crop, maybe flip, and normalize a clip. Returns shape (3, 16, 112, 112)."""
    max_top = RESIZE_HEIGHT - CROP_SIZE
    max_left = RESIZE_WIDTH - CROP_SIZE
    if training:
        top = torch.randint(max_top + 1, ()).item()
        left = torch.randint(max_left + 1, ()).item()
    else:
        top = max_top // 2
        left = max_left // 2
    frames = frames[:, top:top + CROP_SIZE, left:left + CROP_SIZE]
    if training and torch.rand(()).item() < 0.5:
        frames = frames[:, :, ::-1]  # mirror left to right

    clip = torch.from_numpy(frames.copy()).permute(3, 0, 1, 2).float() / 255
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if model_name == "resnet18" else (R3D_MEAN, R3D_STD)
    mean = torch.tensor(mean).view(3, 1, 1, 1)
    std = torch.tensor(std).view(3, 1, 1, 1)
    return (clip - mean) / std


def video_clips(path, training=False, model_name="r3d18"):
    """Load one video's clip tensors and their time windows in seconds."""
    fps, windows = clip_windows(path)
    clips = torch.stack([preprocess_clip(read_frames(path, start, end), training, model_name)
                         for start, end in windows])
    return clips, [(start / fps, end / fps) for start, end in windows]
