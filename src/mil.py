"""Encode video clips with frozen R3D-18 features and pool scores per source."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import VideoClipDataset, video_metadata
from .model import build_model


@dataclass
class VideoBag:
    """Hold one source label, its cached clip features, and their time windows."""

    path: str
    label: int
    features: torch.Tensor
    windows: list[tuple[float, float]]


def save_checkpoint(path: Path, contents: dict) -> None:
    """Write a checkpoint to a temporary file and atomically replace the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(contents, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_bags(
    data_root: Path,
    split_csv: Path,
    cache: Path,
    device: torch.device,
    clip_batch_size: int,
    seed: int,
    training: bool = False,
    clip_seconds: float = 2.0,
) -> tuple[list[VideoBag], str]:
    """Get one feature matrix per video, reusing features for identical inputs."""
    root = data_root.resolve()
    dataset = VideoClipDataset(
        root, split_csv, training=training, normal_clip_seconds=clip_seconds, video_labels_only=True
    )
    paths = dict.fromkeys(clip.path for clip in dataset.clips)
    fingerprint = sha256(split_csv.read_bytes())
    fingerprint.update(f"r3d18-mil-v1|{training}|{seed}|{clip_seconds}|{device.type}".encode())
    for path in paths:
        stat = path.stat()
        fingerprint.update(f"{path}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    key = fingerprint.hexdigest()

    if cache.is_file():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if saved["key"] == key:
            print(f"{split_csv.name}: using cached clip features from {cache}", flush=True)
            return [VideoBag(**entry) for entry in saved["bags"]], key

    torch.manual_seed(seed)
    model = build_model()
    model.fc = nn.Identity()
    model = model.to(device).eval()
    loader = DataLoader(dataset, batch_size=clip_batch_size, shuffle=False)
    features = defaultdict(list)
    windows = defaultdict(list)
    labels = {}
    fps = {path: video_metadata(path)[0] for path in paths}
    print(f"{split_csv.name}: encoding {len(dataset)} clips from {len(paths)} videos on {device}", flush=True)
    offset = 0
    with torch.no_grad():
        for batch_index, (frames, _) in enumerate(loader):
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                batch = model(frames.to(device)).float().cpu()
            for feature, clip in zip(batch, dataset.clips[offset:offset + len(batch)]):
                rate = fps[clip.path]
                features[clip.path].append(feature)
                windows[clip.path].append((clip.start_frame / rate, clip.end_frame / rate))
                labels[clip.path] = clip.label
            offset += len(batch)
            if (batch_index + 1) % 25 == 0 or offset == len(dataset):
                print(f"{split_csv.name}: encoded {offset}/{len(dataset)} clips", flush=True)

    entries = [
        dict(
            path=path.relative_to(root).as_posix(), label=labels[path],
            features=torch.stack(features[path]), windows=windows[path],
        )
        for path in paths
    ]
    save_checkpoint(cache, {"key": key, "bags": entries})
    return [VideoBag(**entry) for entry in entries], key


def clip_scores(head: nn.Linear, features: torch.Tensor) -> torch.Tensor:
    """Convert each clip's two class logits into one shoplifting log-odds score."""
    logits = head(features)
    return logits[:, 1] - logits[:, 0]


def bag_scores(head: nn.Linear, bags: list[VideoBag]) -> torch.Tensor:
    """Pool each source video's clip scores to its highest log-odds score."""
    if not bags:
        raise ValueError("expected at least one video bag")
    features = torch.cat([bag.features for bag in bags])
    scores = clip_scores(head, features).split([len(bag.features) for bag in bags])
    return torch.stack([group.max() for group in scores])
