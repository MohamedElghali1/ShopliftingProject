"""The one file the notebooks import from, divided by step.

Each function is a copy of the one in the file named above its section.
Change both together; tests/test_notebooks.py checks that they match.
"""


from dataclasses import asdict, dataclass
from dataclasses import dataclass
from pathlib import Path
import argparse
import csv
import json
import random

from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.video import R3D_18_Weights, r3d_18
import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch


# ======================================================================
# Data: read the split lists and load clips  (src/data.py)
# ======================================================================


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


# ======================================================================
# Model: build and load the networks  (src/model.py)
# ======================================================================


def build_model(model_name="r3d18"):
    """Load pretrained weights, freeze the encoder, and add a new head."""
    if model_name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    else:
        model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)  # new layers are trainable
    return model


def load_trained_model(checkpoint, device):
    """Load a trained R3D-18 (Stage 1 or Stage 2) and its chosen threshold."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model()
    model.fc.load_state_dict(state["head"])
    if "layer4" in state:  # only Stage 2 checkpoints changed layer4
        model.layer4.load_state_dict(state["layer4"])
    return model.to(device).eval(), state["threshold"]


# ======================================================================
# MIL: encode videos and score them  (src/mil.py)
# ======================================================================


CLIPS_PER_BATCH = 4


@dataclass
class VideoBag:
    """One video: its label, one feature row per clip, and each clip's time window."""

    path: str
    label: int
    features: torch.Tensor
    windows: list


def encode_batch(model, clips, model_name):
    """Return one feature row per clip, averaging frames for ResNet-18."""
    if model_name == "r3d18":
        return model(clips)
    count, _, frames, _, _ = clips.shape
    images = clips.transpose(1, 2).flatten(0, 1)
    features = model(images)
    return features.reshape(count, frames, -1).mean(dim=1)


def load_bags(data_root, split_csv, cache_file, device, seed, training=False, model_name="r3d18"):
    """Encode the videos with the selected frozen model, or reuse their features."""
    # If any of these change, the saved features are out of date.
    key = {"split": Path(split_csv).read_text(), "seed": seed, "training": training}
    if model_name == "resnet18":
        key["model"] = model_name  # older keys belong to R3D-18
    if cache_file.is_file():
        saved = torch.load(cache_file, weights_only=True)
        if saved.get("key") == key:
            print(f"Using saved features from {cache_file}")
            return [VideoBag(**bag) for bag in saved["bags"]]

    torch.manual_seed(seed)
    if training and model_name == "resnet18":
        build_model()  # advance the crop seed exactly as the R3D-18 run did
        with torch.random.fork_rng(devices=[]):
            model = build_model(model_name)
    else:
        model = build_model(model_name)
    model.fc = nn.Identity()  # output the 512 features instead of 2 class scores
    model.to(device).eval()

    # Skip one random number so training crops match the run in docs/mil_results.md.
    torch.empty((), dtype=torch.int64).random_()

    rows = read_split(split_csv)
    bags = []
    for number, row in enumerate(rows, start=1):
        video_path = Path(data_root) / row["path"]
        clips, windows = video_clips(video_path, training, model_name)
        with torch.no_grad():
            features = [encode_batch(model, batch.to(device), model_name).cpu()
                        for batch in clips.split(CLIPS_PER_BATCH)]
        bags.append({
            "path": row["path"],
            "label": int(row["label"]),
            "features": torch.cat(features),
            "windows": windows,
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


# ======================================================================
# Evaluate: pick a threshold and measure  (src/evaluate.py)
# ======================================================================


@dataclass
class Prediction:
    """The result for one video, including the time window that decided it."""

    path: str
    label: int
    probability: float
    start_seconds: float
    end_seconds: float


def video_prediction(path, label, scores, windows):
    """Turn the highest clip score and its window into a video prediction."""
    score, index = scores.max(dim=0)
    start, end = windows[index.item()]
    return Prediction(path, label, score.sigmoid().item(), start, end)


@torch.no_grad()
def predict_videos(head, bags):
    """Score every video from its cached clip features."""
    return [video_prediction(bag.path, bag.label, clip_scores(head, bag.features), bag.windows)
            for bag in bags]


def choose_threshold(predictions):
    """Find the probability cut-off with the best F1. Ties go to the one nearest 0.5."""
    labels = [p.label for p in predictions]
    candidates = sorted({p.probability for p in predictions})

    def rank(threshold):
        decisions = [p.probability >= threshold for p in predictions]
        return round(f1_score(labels, decisions), 10), -abs(threshold - 0.5)

    return max(candidates, key=rank)


def video_metrics(predictions, threshold):
    """Compute the metrics for the shoplifting class at the given threshold."""
    labels = [p.label for p in predictions]
    probabilities = [p.probability for p in predictions]
    decisions = [probability >= threshold for probability in probabilities]
    return {
        "videos": len(labels),
        "shoplifting_videos": sum(labels),
        "threshold": threshold,
        "precision": float(precision_score(labels, decisions, zero_division=0)),
        "recall": float(recall_score(labels, decisions, zero_division=0)),
        "f1": float(f1_score(labels, decisions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, decisions, labels=[0, 1]).tolist(),
    }


def validation_result(predictions):
    """Return the validation metrics and loss used to pick the best epoch."""
    threshold = choose_threshold(predictions)
    loss = F.binary_cross_entropy(
        torch.tensor([p.probability for p in predictions]),
        torch.tensor([p.label for p in predictions], dtype=torch.float32),
    ).item()
    return video_metrics(predictions, threshold), loss


def write_results(output, predictions, metrics, name="validation"):
    """Save the metrics as JSON and one CSV row per video."""
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    with open(output / f"{name}_windows.csv", "w", newline="", encoding="utf-8") as file:
        columns = ["path", "label", "probability", "start_seconds", "end_seconds", "predicted_label"]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for p in predictions:
            predicted = int(p.probability >= metrics["threshold"])
            writer.writerow({**asdict(p), "predicted_label": predicted})


# ======================================================================
# Training, stage 1  (src/train.py)
# ======================================================================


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
        metrics, val_loss = validation_result(predictions)
        f1, threshold = metrics["f1"], metrics["threshold"]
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


def train_main():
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


# ======================================================================
# Score a video over time  (src/demo.py)
# ======================================================================


TOLERANCE = 1e-4


def score_windows(model, path, windows, device):
    """Return the shoplifting probability of every window."""
    probabilities = []
    for start, end in windows:
        clip = preprocess_clip(read_frames(path, start, end)).unsqueeze(0).to(device)
        with torch.no_grad():
            probabilities.append(clip_scores(model, clip).sigmoid().item())
    return probabilities


# ======================================================================
# Fine-tuning, stage 2  (src/finetune.py)
# ======================================================================


SEED = 42
VIDEOS_PER_STEP = 8


@torch.no_grad()
def score_clips(model, clips, device):
    """Score two clips at a time without keeping their activations."""
    with torch.autocast(device, enabled=device == "cuda"):
        scores = [clip_scores(model, batch.to(device)).float().cpu() for batch in clips.split(2)]
    return torch.cat(scores)


def finetune_epoch(model, rows, root, optimizer, scaler, device, seed):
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
        loss = finetune_epoch(model, train_rows, args.data_root, optimizer, scaler, device, SEED + epoch)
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


def finetune_main():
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
