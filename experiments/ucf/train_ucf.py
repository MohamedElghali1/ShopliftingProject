"""Run the project's two training stages on the MNNIT + UCF lists, leaving the old model alone.

The lists are read from data/ucf-run/splits/, because the project scripts read splits/ relative to
the current folder. Very long videos are loaded a few clips at a time so they fit in memory.
"""

import os
import sys
from pathlib import Path

import torch

REPO = Path.cwd()
RUN = REPO / "data" / "ucf-run"
sys.path.insert(0, str(REPO))

from src import data, finetune, mil, train  # noqa: E402

LONG = 300  # windows (10 minutes); shorter videos are loaded as usual


class LazyClips:
    """Stands in for the stacked clip tensor, reading clips only when they are used."""

    def __init__(self, path, windows, training, model_name):
        self.path, self.windows = path, windows
        self.training, self.model_name = training, model_name

    def __getitem__(self, part):
        return torch.stack([
            data.preprocess_clip(data.read_frames(self.path, start, end), self.training, self.model_name)
            for start, end in self.windows[part]])

    def split(self, size):
        return (self[first:first + size] for first in range(0, len(self.windows), size))


def video_clips(path, training=False, model_name="r3d18"):
    fps, windows = data.clip_windows(path)
    if len(windows) <= LONG:
        return data.video_clips(path, training, model_name)
    print(f"long video, loading in parts: {Path(path).name} ({len(windows)} windows)", flush=True)
    return (LazyClips(path, windows, training, model_name),
            [(start / fps, end / fps) for start, end in windows])


mil.video_clips = finetune.video_clips = video_clips
os.chdir(RUN)
data_root = str(REPO / "data")
stage1, stage2 = RUN / "stage1", RUN / "stage2"

if not (stage1 / "best.pt").is_file():
    sys.argv = ["train", "--data-root", data_root, "--output", str(stage1)]
    train.main()

sys.argv = ["finetune", "--data-root", data_root, "--stage1", str(stage1 / "best.pt"),
            "--output", str(stage2)]
if (stage2 / "latest.pt").is_file():
    sys.argv.append("--resume")
finetune.main()
