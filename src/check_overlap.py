"""Find videos that were cut from the same recording but put in different splits."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .data import read_split

SIZE = (160, 120)  # width, height used to compare frames
PIXEL_CHANGE = 20  # grey levels (0-255) before a pixel counts as different
MAX_CHANGED = 0.01  # two frames match if under 1% of their pixels differ
MIN_SHARED = 0.5  # report a pair if half of the sampled frames match in step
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


def main():
    """Compare every pair of videos from different splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    split_of, frames, digest = {}, {}, {}
    for split in ("train", "val", "test"):
        for row in read_split(Path("splits") / f"{split}.csv"):
            path = row["path"]
            split_of[path] = split
            frames[path] = grey_frames(args.data_root / path)
            digest[path] = hashlib.sha256((args.data_root / path).read_bytes()).hexdigest()

    leaked = {}  # (held-out split, earlier split) -> held-out videos seen there
    for a, b in combinations(split_of, 2):  # a is from the same or an earlier split than b
        if split_of[a] == split_of[b]:
            continue
        identical = digest[a] == digest[b]
        shared = 1.0 if identical else max(shared_fraction(frames[a], frames[b]),
                                           shared_fraction(frames[b], frames[a]))
        if shared >= MIN_SHARED:
            note = "identical file" if identical else f"{shared:.0%} shared"
            print(f"{split_of[a]:5} {a}  <->  {split_of[b]:4} {b}  ({note})")
            leaked.setdefault((split_of[b], split_of[a]), set()).add(b)

    for (held_out, seen_in), videos in sorted(leaked.items()):
        total = sum(split == held_out for split in split_of.values())
        print(f"{len(videos)} of {total} {held_out} videos share footage with {seen_in}")


if __name__ == "__main__":
    main()
