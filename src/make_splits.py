"""Divide the videos into train, validation and test, keeping each group together."""

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from .data import read_split

COLUMNS = ("path", "label", "group")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
ATTEMPTS = 64


def split_error(counts, totals, ratio):
    """How far a split is from its target share of each class (0 is perfect)."""
    return sum((counts[label] / total - ratio) ** 2 for label, total in totals.items())


def assign_groups(videos, seed):
    """Return {"train": rows, "val": rows, "test": rows} with no group in two splits."""
    groups = defaultdict(list)
    for video in videos:
        groups[video["group"]].append(video)
    # A group can hold several videos, sometimes of both classes.
    group_counts = {name: Counter(v["label"] for v in rows) for name, rows in groups.items()}
    totals = Counter(v["label"] for v in videos)
    names = sorted(groups)

    rng = random.Random(seed)
    best_error = float("inf")
    for _ in range(ATTEMPTS):
        # Biggest groups first; groups of the same size come in a random order.
        rng.shuffle(names)
        order = sorted(names, key=lambda name: len(groups[name]), reverse=True)
        assignment = {split: [] for split in RATIOS}
        counts = {split: Counter() for split in RATIOS}
        for name in order:

            def cost(split):
                after = split_error(counts[split] + group_counts[name], totals, RATIOS[split])
                return after - split_error(counts[split], totals, RATIOS[split])

            chosen = min(RATIOS, key=cost)  # the split that needs this group most
            assignment[chosen].append(name)
            counts[chosen] += group_counts[name]

        error = sum(split_error(counts[s], totals, RATIOS[s]) for s in RATIOS)
        both_classes = all(counts[s][label] for s in RATIOS for label in totals)
        if both_classes and error < best_error:
            best_error, best = error, assignment

    return {
        split: sorted(
            (video for name in names for video in groups[name]), key=lambda v: v["path"]
        )
        for split, names in best.items()
    }


def write_splits(folder, splits):
    """Write one CSV per split. Mode "x" refuses to overwrite a saved split."""
    for name, videos in splits.items():
        with open(folder / f"{name}.csv", "x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(videos)


def main():
    """Read splits/groups.csv and write train.csv, val.csv and test.csv."""
    splits = assign_groups(read_split("splits/groups.csv"), seed=42)
    write_splits(Path("splits"), splits)
    for name, videos in splits.items():
        theft = sum(v["label"] == "1" for v in videos)
        print(f"{name}: {len(videos)} videos ({theft} shoplifting)")


if __name__ == "__main__":
    main()
