"""Train a max-pooling MIL head using frozen R3D-18 clip features."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from .evaluate import choose_threshold, predict_videos, video_metrics, write_validation
from .mil import VideoBag, bag_scores, load_bags, save_checkpoint


def check_split_boundaries(train_csv: Path, val_csv: Path) -> None:
    """Reject any source path or group that occurs in both splits."""
    contents = []
    for path in (train_csv, val_csv):
        with path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != ["path", "label", "group"]:
                raise ValueError(f"expected columns path,label,group in {path}")
            rows = list(reader)
            if any(not row["path"] or not row["group"] for row in rows):
                raise ValueError(f"expected a path and group for every video in {path}")
            contents.append(rows)
    for field in ("path", "group"):
        train, val = ({item[field].strip().casefold() for item in rows} for rows in contents)
        if train & val:
            raise ValueError(f"train and validation must not share a {field}")


def train_epoch(
    head: nn.Linear,
    bags: list[VideoBag],
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    seed: int,
    positive_weight: float,
) -> float:
    """Update the head with shuffled batches, one loss term per source video."""
    head.train()
    indices = list(range(len(bags)))
    Random(seed).shuffle(indices)
    loss_sum = 0.0
    for offset in range(0, len(indices), batch_size):
        batch = [bags[index] for index in indices[offset:offset + batch_size]]
        scores = bag_scores(head, batch)
        labels = scores.new_tensor([bag.label for bag in batch])
        loss = F.binary_cross_entropy_with_logits(scores, labels, pos_weight=scores.new_tensor(positive_weight))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(batch)
    return loss_sum / len(bags)


def fit_head(train: list[VideoBag], val: list[VideoBag], args, keys: dict) -> None:
    """Train or resume a head and retain the epoch with the best validation F1."""
    positives = sum(bag.label for bag in train)
    if not 0 < positives < len(train) or {bag.label for bag in val} != {0, 1}:
        raise ValueError("training and validation each need both video classes")
    positive_weight = (len(train) - positives) / positives
    torch.manual_seed(args.seed)
    head = nn.Linear(train[0].features.shape[1], 2)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    settings = {
        "seed": args.seed, "clip_seconds": args.clip_seconds, "batch_size": args.batch_size,
        "lr": args.lr, "weight_decay": args.weight_decay, "feature_keys": keys,
    }
    latest_path, best_path = args.output / "latest.pt", args.output / "best.pt"
    start_epoch, stale_epochs = 1, 0
    best_f1, best_loss = -1.0, float("inf")
    if args.resume:
        latest = torch.load(latest_path, map_location="cpu", weights_only=True)
        if latest["settings"] != settings:
            raise ValueError("resume settings or data differ from the saved run")
        head.load_state_dict(latest["head"])
        optimizer.load_state_dict(latest["optimizer"])
        start_epoch = latest["epoch"] + 1
        stale_epochs = latest["stale_epochs"]
        best_f1, best_loss = latest["best_f1"], latest["best_loss"]

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = train_epoch(head, train, optimizer, args.batch_size, args.seed + epoch, positive_weight)
        predictions = predict_videos(head, val)
        threshold = choose_threshold(predictions)
        metrics = video_metrics(predictions, threshold)
        val_loss = F.binary_cross_entropy(
            torch.tensor([item.probability for item in predictions]),
            torch.tensor([item.label for item in predictions], dtype=torch.float32),
        ).item()
        improved = (metrics["f1"], -val_loss) > (best_f1, -best_loss)
        if improved:
            best_f1, best_loss = metrics["f1"], val_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        snapshot = {
            "head": head.state_dict(), "optimizer": optimizer.state_dict(), "settings": settings,
            "epoch": epoch, "stale_epochs": stale_epochs, "best_f1": best_f1,
            "best_loss": best_loss, "threshold": threshold,
        }
        if improved:
            save_checkpoint(best_path, snapshot)
        save_checkpoint(latest_path, snapshot)
        print(
            f"epoch {epoch:02d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_f1={metrics['f1']:.4f}  threshold={threshold:.4f}", flush=True
        )
        if stale_epochs >= args.patience:
            print(f"Early stopping after {args.patience} epochs without improvement.", flush=True)
            break

    best = torch.load(best_path, map_location="cpu", weights_only=True)
    head.load_state_dict(best["head"])
    predictions = predict_videos(head, val)
    metrics = video_metrics(predictions, best["threshold"])
    write_validation(args.output, predictions, metrics)
    print(f"Selected epoch {best['epoch']}", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


def main() -> None:
    """Read settings, encode the fixed training and validation splits, and fit the head."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--train-csv", type=Path, default=Path("splits/train.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("splits/val.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/mil-r3d18"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--clip-batch-size", type=int, default=4)
    parser.add_argument("--clip-seconds", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=8, help="videos per training batch")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.clip_batch_size, args.batch_size, args.epochs, args.patience) < 1:
        parser.error("threads, batch sizes, epochs, and patience must be positive")
    if not (isfinite(args.lr) and args.lr > 0 and isfinite(args.weight_decay) and args.weight_decay >= 0):
        parser.error("learning rate must be positive and weight decay must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    paths = [args.output / name for name in ("latest.pt", "best.pt")]
    if args.resume and not all(path.is_file() for path in paths):
        parser.error("resuming requires latest.pt and best.pt in the output directory")
    if not args.resume and any(path.exists() for path in paths):
        parser.error("output already contains a checkpoint; use --resume or another directory")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    check_split_boundaries(args.train_csv, args.val_csv)
    train, train_key = load_bags(
        args.data_root, args.train_csv, args.output / "train-features.pt", device,
        args.clip_batch_size, args.seed, training=True, clip_seconds=args.clip_seconds,
    )
    val, val_key = load_bags(
        args.data_root, args.val_csv, args.output / "val-features.pt", device,
        args.clip_batch_size, args.seed, clip_seconds=args.clip_seconds,
    )
    fit_head(train, val, args, {"train": train_key, "val": val_key})


if __name__ == "__main__":
    main()
