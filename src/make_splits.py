"""Prepare group annotations and create fixed, group-disjoint dataset splits."""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random

from .inspect_data import find_labeled_videos


FIELDS = ("path", "label", "group")
LABELS = {"Normal": 0, "Shoplifting": 1}
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEARCH_ATTEMPTS = 64


@dataclass(frozen=True)
class Video:
    """Store a source video path, binary label, and human-assigned group ID."""

    path: str
    label: int
    group: str


def read_groups(path: Path, inventory: dict[str, int]) -> list[Video]:
    """Read the reviewed annotations and require one group per inventoried path."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"expected columns path,label,group in {path}")
        videos = {}
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"invalid CSV column count on row {reader.line_num}")
            name = row["path"]
            if name in videos:
                raise ValueError(f"duplicate annotation for {name}")
            if name not in inventory or row["label"].strip() != str(inventory[name]):
                raise ValueError(f"unexpected path or label on row {reader.line_num}: {name}")
            videos[name] = Video(name, inventory[name], row["group"].strip().casefold())

    missing = inventory.keys() - videos.keys()
    if missing:
        raise ValueError(f"{len(missing)} video paths are missing from {path}")
    blank = sum(not video.group for video in videos.values())
    if blank:
        raise ValueError(f"{blank} videos still need a group ID in {path}")
    return [videos[name] for name in sorted(videos)]


def assign_groups(videos: list[Video], seed: int) -> dict[str, list[Video]]:
    """Search for a balanced 70/15/15 assignment without breaking any groups."""
    groups = defaultdict(list)
    for video in videos:
        groups[video.group].append(video)

    group_counts = {
        name: Counter(video.label for video in members) for name, members in groups.items()
    }
    mixed = sorted(name for name, counts in group_counts.items() if len(counts) == 2)
    normal = sorted(name for name, counts in group_counts.items() if 1 not in counts)
    positive = sorted(name for name, counts in group_counts.items() if 0 not in counts)
    if len(mixed) + min(len(normal), len(positive)) < len(RATIOS):
        raise ValueError(
            "Too few groups to put both classes in each fixed split. Review whether a "
            "separate grouped test set and grouped k-fold on train+validation are feasible."
        )

    totals = Counter(video.label for video in videos)
    rng = Random(seed)
    best_score = float("inf")
    best_assignment = {}

    for _ in range(SEARCH_ATTEMPTS):
        rng.shuffle(normal)
        rng.shuffle(positive)
        starters = [(name,) for name in mixed] + list(zip(normal, positive))
        rng.shuffle(starters)
        assignment = {split: list(names) for split, names in zip(RATIOS, starters)}
        counts = {split: Counter() for split in RATIOS}
        for split, names in assignment.items():
            for name in names:
                counts[split].update(group_counts[name])

        assigned = {name for names in assignment.values() for name in names}
        remaining = sorted(groups.keys() - assigned)
        rng.shuffle(remaining)
        remaining.sort(key=lambda name: len(groups[name]), reverse=True)
        for name in remaining:
            split = min(
                RATIOS,
                key=lambda split: (
                    split_error(counts[split] + group_counts[name], totals, RATIOS[split])
                    - split_error(counts[split], totals, RATIOS[split])
                ),
            )
            assignment[split].append(name)
            counts[split].update(group_counts[name])

        score = sum(split_error(counts[split], totals, RATIOS[split]) for split in RATIOS)
        if score < best_score:
            best_score = score
            best_assignment = assignment

    return {
        split: sorted(
            (video for name in names for video in groups[name]), key=lambda video: video.path
        )
        for split, names in best_assignment.items()
    }


def split_error(counts: Counter, totals: Counter, ratio: float) -> float:
    """Measure the squared size error in each class as a fraction of that class."""
    return sum((counts[label] / total - ratio) ** 2 for label, total in totals.items())


def write_csvs(directory: Path, files: dict[str, list[Video]]) -> None:
    """Write new manifest files and preserve any annotations or splits already present."""
    directory.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for name, videos in files.items():
            path = directory / f"{name}.csv"
            with path.open("x", newline="", encoding="utf-8") as file:
                created.append(path)
                writer = csv.writer(file)
                writer.writerow(FIELDS)
                writer.writerows((video.path, video.label, video.group) for video in videos)
    except OSError:
        for path in created:
            path.unlink()
        raise


def main() -> None:
    """Create the annotation template or validate it and write the fixed splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--init", action="store_true", help="write a blank groups.csv template")
    args = parser.parse_args()

    try:
        inventory = {
            path.relative_to(args.data_root).as_posix(): LABELS[label]
            for path, label in find_labeled_videos(args.data_root)
        }
        if args.init:
            groups = [Video(path, label, "") for path, label in sorted(inventory.items())]
            write_csvs(args.splits_dir, {"groups": groups})
            print(f"Wrote {len(groups)} blank group entries to {args.splits_dir / 'groups.csv'}")
            return

        videos = read_groups(args.splits_dir / "groups.csv", inventory)
        splits = assign_groups(videos, seed=42)
        write_csvs(args.splits_dir, splits)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    for name, members in splits.items():
        counts = Counter(video.label for video in members)
        print(f"{name}: {len(members)} videos ({counts[0]} normal, {counts[1]} shoplifting)")


if __name__ == "__main__":
    main()
