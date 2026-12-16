"""Add the UCF videos to the MNNIT train and validation lists, and hold some out for testing."""

import csv
import random
from pathlib import Path

from_data = Path("data")
out = from_data / "ucf-run" / "splits"

# Normal videos filmed in the same place get one group, so they stay in one list.
# Read as: video 876 joins the group of video 063.
SAME_PLACE = {"876": "063", "934": "933", "894": "893", "904": "903", "905": "903",
              "937": "936", "915": "907", "910": "909", "870": "869"}
# These three shop videos are always held out, so the demo can show them unseen.
ALWAYS_TEST = ("Shoplifting018_", "Shoplifting022_", "Shoplifting047_")


def group_of(path):
    """Return the group name of a video: itself, unless it shares a place with another one."""
    if "Normal_Videos_" in path:
        number = path.split("_")[-2]
        path = path.replace(number, SAME_PLACE.get(number, number))
    return path.lower()


def videos(folder):
    """List a folder's videos as paths relative to data/."""
    return [f"{folder}/{video.name}" for video in sorted((from_data / folder).glob("*.mp4"))]


out.mkdir(parents=True, exist_ok=False)  # never overwrite the lists of an earlier run
rng = random.Random(42)
ucf = {"train": [], "val": [], "test": []}
# Split thefts and normal videos separately, so every list gets both.
for label, folder in ((1, "ucf-crime-shoplifting"), (0, "ucf-crime-normal")):
    groups = {}
    for path in videos(folder):
        groups.setdefault(group_of(path), []).append(path)

    first = [group for group in groups if any(name.lower() in group for name in ALWAYS_TEST)]
    rest = sorted(group for group in groups if group not in first)
    rng.shuffle(rest)
    order = first + rest

    # About 20% of the groups go to test, 15% to validation and the rest to training.
    test_end = round(0.2 * len(order))
    val_end = test_end + round(0.15 * len(order))
    parts = {"test": order[:test_end], "val": order[test_end:val_end], "train": order[val_end:]}
    for name, chosen in parts.items():
        ucf[name] += [{"path": path, "label": label, "group": group}
                      for group in chosen for path in groups[group]]

for name, rows in ucf.items():
    if name == "test":
        target = "ucf_test"  # UCF only; the MNNIT test list is left as it is
    else:
        target = name
        with open(f"splits/{name}.csv", newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file)) + rows
    with open(out / f"{target}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("path", "label", "group"))
        writer.writeheader()
        writer.writerows(rows)
    thefts = sum(str(row["label"]) == "1" for row in rows)
    print(f"{target}: {len(rows)} videos, {thefts} shoplifting")
