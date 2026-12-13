"""Fine-tune R3D-18 layer4 and its head on whole-video labels."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import read_split, video_clips
from .evaluate import validation_result, video_metrics, video_prediction, write_results
from .mil import clip_scores
from .model import build_model
from .train import check_no_leakage

SEED = 42
VIDEOS_PER_STEP = 8


@torch.no_grad()
def score_clips(model, clips, device):
    """Score two clips at a time without keeping their activations."""
    with torch.autocast(device, enabled=device == "cuda"):
        scores = [clip_scores(model, batch.to(device)).float().cpu() for batch in clips.split(2)]
    return torch.cat(scores)


def train_epoch(model, rows, root, optimizer, scaler, device, seed):
    """Use the highest-scoring clip to calculate each video's training loss."""
    rows = rows.copy()
    random.Random(seed).shuffle(rows)
    torch.manual_seed(seed)
    positives = sum(row["label"] == "1" for row in rows)
    weight = torch.tensor((len(rows) - positives) / positives, device=device)
    total_loss = 0.0

    for first in range(0, len(rows), VIDEOS_PER_STEP):
        batch = rows[first:first + VIDEOS_PER_STEP]
        optimizer.zero_grad()
        for row in batch:
            clips, _ = video_clips(root / row["path"], training=True)
            index = score_clips(model, clips, device).argmax().item()
            clip = clips[index:index + 1].to(device)
            label = torch.tensor([float(row["label"])], device=device)
            with torch.autocast(device, enabled=device == "cuda"):
                score = clip_scores(model, clip)
                loss = F.binary_cross_entropy_with_logits(score, label, pos_weight=weight)
            scaler.scale(loss / len(batch)).backward()
            total_loss += loss.item()
        scaler.step(optimizer)
        scaler.update()
    return total_loss / len(rows)


def predict_split(model, rows, root, device):
    """Score each source and retain its highest-scoring window."""
    predictions = []
    for row in rows:
        clips, windows = video_clips(root / row["path"])
        scores = score_clips(model, clips, device)
        predictions.append(video_prediction(row["path"], int(row["label"]), scores, windows))
    return predictions


def save_checkpoint(path, state):
    """Replace the previous checkpoint only after the new one is written."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def restore_model(model, state):
    """Restore the two parts that changed during training."""
    model.layer4.load_state_dict(state["layer4"])
    model.fc.load_state_dict(state["head"])


def fit(model, train_rows, val_rows, args, device):
    """Train layer4 and the head, or resume from the last completed epoch."""
    model.to(device).eval()  # both passes use the same stored BatchNorm statistics
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW([
        {"params": model.layer4.parameters(), "lr": 1e-4},
        {"params": model.fc.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "latest.pt"
    best = args.output / "best.pt"
    start, best_epoch = 1, 0
    best_rank = (-1.0, float("-inf"))
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        restore_model(model, state)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start = state["epoch"] + 1
        best_rank, best_epoch = state["best_rank"], state["best_epoch"]
    else:
        stage1 = torch.load(args.stage1, map_location="cpu", weights_only=True)
        model.fc.load_state_dict(stage1["head"])

    for epoch in range(start, args.epochs + 1):
        print(f"Starting stage 2 epoch {epoch} on {device}", flush=True)
        loss = train_epoch(model, train_rows, args.data_root, optimizer, scaler, device, SEED + epoch)
        predictions = predict_split(model, val_rows, args.data_root, device)
        metrics, val_loss = validation_result(predictions)
        rank = (metrics["f1"], -val_loss)
        state = {"layer4": model.layer4.state_dict(), "head": model.fc.state_dict(),
                 "epoch": epoch, "threshold": metrics["threshold"]}
        if rank > best_rank:
            best_rank, best_epoch = rank, epoch
            save_checkpoint(best, state)
            write_results(args.output, predictions, metrics)
        save_checkpoint(latest, {**state, "optimizer": optimizer.state_dict(),
                                 "scaler": scaler.state_dict(), "best_rank": best_rank,
                                 "best_epoch": best_epoch})
        print(f"epoch {epoch:02d}  train_loss={loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_f1={metrics['f1']:.4f}  threshold={metrics['threshold']:.4f}", flush=True)
        if epoch - best_epoch >= 8:
            break

    state = torch.load(best, map_location="cpu", weights_only=True)
    restore_model(model, state)
    predictions = predict_split(model, val_rows, args.data_root, device)
    metrics = video_metrics(predictions, state["threshold"])
    write_results(args.output, predictions, metrics)
    print(f"Best epoch: {state['epoch']}")
    print(json.dumps(metrics, indent=2))


def main():
    """Start Stage 2 on the fixed train and validation splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--stage1", type=Path, default=Path("data/mil-r3d18/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("data/mil-r3d18-stage2"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = Path("splits/train.csv"), Path("splits/val.csv")
    check_no_leakage(train, val)
    fit(build_model(), read_split(train), read_split(val), args, device)


if __name__ == "__main__":
    main()
