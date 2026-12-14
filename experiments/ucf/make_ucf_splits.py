"""Add UCF shoplifting and normal videos to the MNNIT splits, with a held-out UCF test list."""

import csv
import random
from pathlib import Path

import cv2

ROOT = Path.cwd()
OUT = ROOT / "data" / "ucf-run" / "splits"
OUT.mkdir(parents=True, exist_ok=False)
MAX_SECONDS = float('inf')

NORMAL = sorted(q.name.split("_")[2] for q in (ROOT / "data/ucf-crime-normal").glob("*.mp4"))
SAME_CAMERA = [("063", "876"), ("933", "934"), ("893", "894"), ("903", "904"), ("903", "905"),
               ("936", "937"), ("907", "915"), ("909", "910"), ("869", "870")]  # same place, one split


def seconds(path):
    capture = cv2.VideoCapture(str(ROOT / "data" / path))
    result = capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    return result


theft = [f"ucf-crime-shoplifting/{p.name}" for p in sorted((ROOT / "data/ucf-crime-shoplifting").glob("*.mp4"))]
normal = [f"ucf-crime-normal/Normal_Videos_{n}_x264.mp4" for n in NORMAL]
left_out = [p for p in theft + normal if seconds(p) > MAX_SECONDS]
theft = [p for p in theft if p not in left_out]
normal = [p for p in normal if p not in left_out]


def group_of(path):
    for first, second in SAME_CAMERA:
        if second in path and "normal" in path:
            return path.replace(second, first).lower()
    return path.lower()


rng = random.Random(42)
splits = {"train": [], "val": [], "test": []}
# Three of the supermarket videos are held out so the demos show them unseen; the rest train.
held = ["018", "022", "047"]
for label, paths in ((1, theft), (0, normal)):
    groups = {}
    for path in paths:
        groups.setdefault(group_of(path), []).append(path)
    forced = [g for g, ps in groups.items() if label == 1 and any(f"Shoplifting{n}_" in p for p in ps for n in held)]
    rest = sorted(g for g in groups if g not in forced)
    rng.shuffle(rest)
    order = forced + rest
    test_size, val_size = round(0.2 * len(order)), round(0.15 * len(order))
    for index, group in enumerate(order):
        name = "test" if index < test_size else "val" if index < test_size + val_size else "train"
        splits[name] += [{"path": p, "label": label, "group": group} for p in groups[group]]

for name, rows in splits.items():
    with open(ROOT / "splits" / f"{name}.csv", newline="", encoding="utf-8-sig") as file:
        mnnit = list(csv.DictReader(file))
    combined = rows if name == "test" else mnnit + rows
    target = "ucf_test" if name == "test" else name
    with open(OUT / f"{target}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("path", "label", "group"))
        writer.writeheader()
        writer.writerows(combined)
    print(f"{target}: {len(combined)} videos, {sum(str(r['label']) == '1' for r in combined)} shoplifting, "
          f"UCF part {len(rows)} ({sum(r['label'] == 1 for r in rows)} shoplifting)")
print("left out as too long:", [Path(p).stem for p in left_out])
print("UCF footage used (minutes):", round(sum(seconds(r["path"]) for rows in splits.values() for r in rows) / 60))
