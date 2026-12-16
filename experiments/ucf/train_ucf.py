"""Run the project's two training stages on the MNNIT + UCF lists, leaving the old model alone.

The project scripts read splits/ from the current folder, so this script moves into data/ucf-run/.
Some UCF videos are very long, so their clips are read a few at a time to save memory.
"""

import os
import sys
from pathlib import Path

import torch

REPO = Path.cwd()
RUN = REPO / "data" / "ucf-run"
sys.path.insert(0, str(REPO))  # so that "src" can be imported

from src import data, finetune, mil, train  # noqa: E402

LONG = 300  # windows (10 minutes)


class LazyClips:
    """Behaves like the tensor of all clips, but reads clips only when they are asked for."""

    def __init__(self, path, windows, training, model_name):
        self.path, self.windows = path, windows
        self.training, self.model_name = training, model_name

    def __getitem__(self, part):
        """Read the clips in one slice, such as clips[0:4]."""
        return torch.stack([
            data.preprocess_clip(data.read_frames(self.path, start, end),
                                 self.training, self.model_name)
            for start, end in self.windows[part]])

    def split(self, size):
        """Give the clips in batches, like Tensor.split."""
        for first in range(0, len(self.windows), size):
            yield self[first:first + size]


def video_clips(path, training=False, model_name="r3d18"):
    """Load a short video as usual, and a long one lazily."""
    fps, windows = data.clip_windows(path)
    if len(windows) <= LONG:
        return data.video_clips(path, training, model_name)
    times = [(start / fps, end / fps) for start, end in windows]
    return LazyClips(path, windows, training, model_name), times


# Make both training stages use the function above.
mil.video_clips = finetune.video_clips = video_clips
data_root = str(REPO / "data")
stage1, stage2 = RUN / "stage1", RUN / "stage2"
os.chdir(RUN)

# Stage 1 trains only the last layer. It is skipped if it already finished.
if not (stage1 / "best.pt").is_file():
    sys.argv = ["train", "--data-root", data_root, "--output", str(stage1)]
    train.main()

# Stage 2 also fine-tunes layer4. It continues from the last saved epoch.
sys.argv = ["finetune", "--data-root", data_root, "--stage1", str(stage1 / "best.pt"),
            "--output", str(stage2)]
if (stage2 / "latest.pt").is_file():
    sys.argv.append("--resume")
finetune.main()
