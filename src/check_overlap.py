"""Find videos that were cut from the same recording, and keep them in one split."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .data import read_split

SIZE = (160, 120)  # width, height used to compare frames
PIXEL_CHANGE = 20  # grey levels (0-255) before a pixel counts as different
MAX_CHANGED = 0.01  # two frames match if under 1% of their pixels differ
MIN_SHARED = 0.1  # a pair overlaps if 1 in 10 sampled frames match in step
STEP = 10  # sample every 10th frame of the first video


def grey_frames(path):
    """Return every frame of a video, small and grey, shape (frames, 120, 160)."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), SIZE))
    capture.release()
    if not frames:
        raise ValueError(f"could not read video: {path}")
    return np.stack(frames)


def shared_fraction(first, second):
    """Return how much of `first` also appears in `second` at one steady time shift."""
    rough = second[:, ::4, ::4].reshape(len(second), -1).astype(np.int16)
    samples = range(0, len(first), STEP)
    shifts = []
    for index in samples:
        small = first[index, ::4, ::4].ravel().astype(np.int16)
        nearest = int(np.abs(rough - small).mean(axis=1).argmin())  # quick search
        difference = np.abs(first[index].astype(np.int16) - second[nearest])
        if (difference > PIXEL_CHANGE).mean() < MAX_CHANGED:  # careful check
            shifts.append(nearest - index)
    if not shifts:
        return 0.0
    # Real shared footage matches at the same time shift again and again.
    best = max(sum(abs(shift - other) <= 2 for shift in shifts) for other in shifts)
    return best / len(samples)


def shared_pairs(paths, data_root):
    """Compare every pair of videos and return (first, second, share) for those that overlap."""
    with ThreadPoolExecutor() as pool:  # several comparisons at once
        frames = dict(zip(paths, pool.map(lambda path: grey_frames(data_root / path), paths)))
        digest = {path: hashlib.sha256((data_root / path).read_bytes()).hexdigest() for path in paths}

        def compare(pair):
            a, b = pair
            if digest[a] == digest[b]:
                return a, b, 1.0  # byte-for-byte the same file
            return a, b, max(shared_fraction(frames[a], frames[b]),
                             shared_fraction(frames[b], frames[a]))

        results = pool.map(compare, combinations(paths, 2))
        return [result for result in results if result[2] >= MIN_SHARED]


def group_videos(paths, pairs):
    """Put videos that are linked by shared footage, directly or in a chain, in one group."""
    parent = {path: path for path in paths}

    def first_of_group(path):
        while parent[path] != path:
            path = parent[path]
        return path

    for a, b, _ in pairs:
        first, second = sorted((first_of_group(a), first_of_group(b)))
        parent[second] = first
    return {path: first_of_group(path).lower() for path in paths}


def write_groups(rows, groups):
    """Save the new group of every video in splits/groups.csv."""
    with open("splits/groups.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["path", "label", "group"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "group": groups[row["path"]]})


def main():
    """Report footage shared between splits, or group the videos before splitting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--write-groups", action="store_true", help="rewrite splits/groups.csv")
    args = parser.parse_args()

    rows = read_split("splits/groups.csv")
    paths = [row["path"] for row in rows]
    pairs = shared_pairs(paths, args.data_root)

    if args.write_groups:
        groups = group_videos(paths, pairs)
        write_groups(rows, groups)
        print(f"{len(pairs)} overlapping pairs: {len(paths)} videos in {len(set(groups.values()))} groups")
        return

    split_of = {row["path"]: split for split in ("train", "val", "test")
                for row in read_split(Path("splits") / f"{split}.csv")}
    leaks = [(a, b, share) for a, b, share in pairs if split_of[a] != split_of[b]]
    for a, b, share in leaks:
        print(f"{split_of[a]:5} {a}  <->  {split_of[b]:5} {b}  ({share:.0%} shared)")
    print(f"{len(leaks)} overlapping pairs cross a split border")


if __name__ == "__main__":
    main()
