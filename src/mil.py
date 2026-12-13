"""Multiple Instance Learning: a video is a "bag" of clips with a single label."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .data import clip_windows, preprocess_clip, read_frames, read_split
from .model import build_model

CLIPS_PER_BATCH = 4


@dataclass
class VideoBag:
    """One video: its label, one feature row per clip, and each clip's time window."""

    path: str
    label: int
    features: torch.Tensor
    windows: list


def load_bags(data_root, split_csv, cache_file, device, seed, training=False):
    """Run every video of a split through frozen R3D-18, or reuse the saved result."""
    # If any of these change, the saved features are out of date.
    key = {"split": Path(split_csv).read_text(), "seed": seed, "training": training}
    if cache_file.is_file():
        saved = torch.load(cache_file, weights_only=True)
        if saved.get("key") == key:
            print(f"Using saved features from {cache_file}")
            return [VideoBag(**bag) for bag in saved["bags"]]

    torch.manual_seed(seed)
    model = build_model()
    model.fc = nn.Identity()  # output the 512 features instead of 2 class scores
    model.to(device).eval()

    # Skip one random number so training crops match the run in docs/mil_results.md.
    torch.empty((), dtype=torch.int64).random_()

    rows = read_split(split_csv)
    bags = []
    for number, row in enumerate(rows, start=1):
        video_path = Path(data_root) / row["path"]
        fps, windows = clip_windows(video_path)
        clips = torch.stack(
            [preprocess_clip(read_frames(video_path, start, end), training) for start, end in windows]
        )
        with torch.no_grad():
            features = [model(batch.to(device)).cpu() for batch in clips.split(CLIPS_PER_BATCH)]
        bags.append({
            "path": row["path"],
            "label": int(row["label"]),
            "features": torch.cat(features),
            "windows": [(start / fps, end / fps) for start, end in windows],
        })
        print(f"Encoded video {number}/{len(rows)}: {row['path']}", flush=True)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"key": key, "bags": bags}, cache_file)
    return [VideoBag(**bag) for bag in bags]


def clip_scores(head, features):
    """Score each clip: shoplifting output minus normal output."""
    outputs = head(features)
    return outputs[:, 1] - outputs[:, 0]


def bag_scores(head, bags):
    """Score each video with the score of its most suspicious clip (max pooling)."""
    return torch.stack([clip_scores(head, bag.features).max() for bag in bags])
