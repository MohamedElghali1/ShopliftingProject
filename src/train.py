"""Train the last layer on video labels, using frozen clip features."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import read_split
from .evaluate import choose_threshold, predict_videos, video_metrics, write_results
from .mil import bag_scores, load_bags


def check_no_leakage(train_csv, val_csv):
    """Stop if a video or a group appears in both training and validation."""
    train_rows = read_split(train_csv)
    val_rows = read_split(val_csv)
    for column in ("path", "group"):
        shared = {row[column] for row in train_rows} & {row[column] for row in val_rows}
        if shared:
            raise ValueError(f"train and validation share a {column}: {sorted(shared)[0]}")


def train_epoch(head, bags, optimizer, batch_size, seed, positive_weight):
    """Go through all training videos once and return the average loss."""
    order = list(range(len(bags)))
    random.Random(seed).shuffle(order)
    total_loss = 0.0
    for first in range(0, len(order), batch_size):
        batch = [bags[i] for i in order[first:first + batch_size]]
        scores = bag_scores(head, batch)
        labels = torch.tensor([bag.label for bag in batch], dtype=torch.float32)
        loss = F.binary_cross_entropy_with_logits(
            scores, labels, pos_weight=torch.tensor(positive_weight)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch)
    return total_loss / len(bags)


def fit_head(train_bags, val_bags, args):
    """Train for several epochs, keep the best one, and report its validation results."""
    positives = sum(bag.label for bag in train_bags)
    positive_weight = (len(train_bags) - positives) / positives  # balances the two classes

    torch.manual_seed(args.seed)
    head = nn.Linear(train_bags[0].features.shape[1], 2)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.output.mkdir(parents=True, exist_ok=True)
    best_f1, best_loss = -1.0, float("inf")
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            head, train_bags, optimizer, args.batch_size, args.seed + epoch, positive_weight
        )
        predictions = predict_videos(head, val_bags)
        threshold = choose_threshold(predictions)
        f1 = video_metrics(predictions, threshold)["f1"]
        val_loss = F.binary_cross_entropy(
            torch.tensor([p.probability for p in predictions]),
            torch.tensor([p.label for p in predictions], dtype=torch.float32),
        ).item()
        print(
            f"epoch {epoch:02d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_f1={f1:.4f}  threshold={threshold:.4f}"
        )

        # Higher F1 wins. If F1 is equal, lower validation loss wins.
        if f1 > best_f1 or (f1 == best_f1 and val_loss < best_loss):
            best_f1, best_loss = f1, val_loss
            epochs_without_improvement = 0
            torch.save(
                {"head": head.state_dict(), "threshold": threshold,
                 "settings": {"seed": args.seed, "model": args.model}, "epoch": epoch},
                args.output / "best.pt",
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping.")
                break

    best = torch.load(args.output / "best.pt", weights_only=True)
    head.load_state_dict(best["head"])
    predictions = predict_videos(head, val_bags)
    metrics = video_metrics(predictions, best["threshold"])
    write_results(args.output, predictions, metrics)
    print(f"Best epoch: {best['epoch']}")
    print(json.dumps(metrics, indent=2))


def main():
    """Read the settings, get the features, and train."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--model", choices=("r3d18", "resnet18"), default="r3d18")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8, help="videos per training step")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()
    args.output = args.output or Path(f"data/mil-{args.model}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_csv = Path("splits/train.csv")
    val_csv = Path("splits/val.csv")
    check_no_leakage(train_csv, val_csv)
    train_bags = load_bags(
        args.data_root, train_csv, args.output / "train-features.pt", device, args.seed,
        training=True, model_name=args.model,
    )
    val_bags = load_bags(
        args.data_root, val_csv, args.output / "val-features.pt", device, args.seed,
        model_name=args.model,
    )
    fit_head(train_bags, val_bags, args)


if __name__ == "__main__":
    main()
