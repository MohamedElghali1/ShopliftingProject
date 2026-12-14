import hashlib, json, re, shutil, sys, urllib.parse, urllib.request
from pathlib import Path

REPO = "mteb/ucf-crime"
FOLDER = "videos/Testing_Normal"
out = Path(sys.argv[1])

with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}/tree/main/{FOLDER}") as r:
    files = [f for f in json.load(r) if f["type"] == "file"]
total = sum(f["size"] for f in files)
print(f"{len(files)} files, {total} bytes; free {shutil.disk_usage(out.parent).free} bytes", flush=True)
if len(files) != 150 or total > 4_800_000_000:
    sys.exit("listing differs from what was approved")

out.mkdir(exist_ok=True)
bad = []
for number, f in enumerate(files, 1):
    name = f["path"].rsplit("/", 1)[-1]
    if not re.fullmatch(r"Normal_Videos_\d{3}_x264\.mp4", name):
        sys.exit(f"unexpected file name: {name!r}")
    target = out / name
    if not target.exists():
        part = out / (name + ".part")
        url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{FOLDER}/{urllib.parse.quote(name)}"
        with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as w:
            shutil.copyfileobj(r, w, 1 << 20)
        part.replace(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    ok = target.stat().st_size == f["size"] and digest == f.get("lfs", {}).get("oid")
    if not ok:
        bad.append(name)
    print(f"{number}/{len(files)} {name} {target.stat().st_size} {'ok' if ok else 'MISMATCH'}", flush=True)
print("mismatched:", bad)
