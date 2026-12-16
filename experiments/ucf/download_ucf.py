"""Download the UCF-Crime videos used in this experiment (about 7.4 GB) into data/."""

import hashlib
import json
import re
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

SITE = "https://huggingface.co"
REPO = "mteb/ucf-crime"
# Folder on the website, local folder, number of videos, size limit in bytes, file name pattern.
PARTS = [
    ("videos/Shoplifting", "data/ucf-crime-shoplifting", 50, 2_700_000_000,
     r"Shoplifting\d{3}_x264\.mp4"),
    ("videos/Testing_Normal", "data/ucf-crime-normal", 150, 4_800_000_000,
     r"Normal_Videos_\d{3}_x264\.mp4"),
]

for folder, local, count, limit, pattern in PARTS:
    with urllib.request.urlopen(f"{SITE}/api/datasets/{REPO}/tree/main/{folder}") as response:
        files = [item for item in json.load(response) if item["type"] == "file"]
    if len(files) != count or sum(item["size"] for item in files) > limit:
        sys.exit(f"{folder} is not what this experiment used")

    out = Path(local)
    out.mkdir(parents=True, exist_ok=True)
    for number, item in enumerate(files, start=1):
        name = item["path"].rsplit("/", 1)[-1]
        if not re.fullmatch(pattern, name):
            sys.exit(f"unexpected file name: {name!r}")
        target = out / name
        if not target.exists():
            part = out / (name + ".part")  # renamed only after the whole file has arrived
            url = f"{SITE}/datasets/{REPO}/resolve/main/{folder}/{urllib.parse.quote(name)}"
            with urllib.request.urlopen(url, timeout=120) as response, open(part, "wb") as file:
                shutil.copyfileobj(response, file)
            part.replace(target)
        # The website publishes a SHA-256 checksum for every video.
        if hashlib.sha256(target.read_bytes()).hexdigest() != item["lfs"]["oid"]:
            sys.exit(f"{target} is damaged: delete it and run again")
        print(f"{number}/{count} {name} ok", flush=True)
