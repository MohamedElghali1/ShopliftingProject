"""Loopback-only demo for trusted MP4 clips. Run alongside Vite."""
import json
import logging
import math
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
cache = ROOT / ".venv/torch-cache"
if cache.exists():
    os.environ.setdefault("TORCH_HOME", str(cache))

import cv2
import torch
from src.demo import TOLERANCE, score_windows, sliding_windows
from src.model import load_trained_model

MAX_SIZE = 50 * 1024 * 1024
LOCK = threading.Lock()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    torch.set_num_threads(min(4, torch.get_num_threads()))


def initialize():
    options = [
        ("mil-r3d18-stage2", "R3D-18 · Local stage 2"),
        ("mil-r3d18-stage2-cpu", "R3D-18 · CPU pilot"),
        ("mil-r3d18", "R3D-18 · Frozen encoder"),
    ]
    for directory, name in options:
        checkpoint = ROOT / "data" / directory / "best.pt"
        if not checkpoint.is_file():
            continue
        try:
            network, threshold = load_trained_model(checkpoint, DEVICE)
            if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("Invalid checkpoint threshold")
            return network, {"ready": True, "name": name, "threshold": float(threshold)}
        except Exception:
            logging.exception("Could not load %s", checkpoint)
            return None, {"ready": False, "error": "Could not load the local model. Check the API log and weights."}
    return None, {"ready": False, "error": "No R3D-18 checkpoint found. Install trained weights and restart the API."}


def analyze(path):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not (1 <= fps <= 120 and count > 0 and 0 < width * height <= 1920 * 1080):
            raise ValueError("Unsupported video")
        if count / fps > 30:
            return {"error": "Choose a clip up to 30 seconds long."}
    finally:
        capture.release()

    windows = sliding_windows(count, fps, 1.0)
    scores = score_windows(model, path, windows, DEVICE)
    if not all(math.isfinite(value) for value in scores):
        raise ValueError("Invalid scores")
    best = max(range(len(scores)), key=scores.__getitem__)
    start, end = windows[best]
    return {**status, "score": scores[best], "review": scores[best] >= status["threshold"] - TOLERANCE,
            "start": start / fps, "end": end / fps, "windows": len(scores)}


class Handler(BaseHTTPRequestHandler):
    timeout = 45

    def reply(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/status":
            self.reply(200, status)
        else:
            self.reply(404, {"error": "Unknown endpoint."})

    def do_POST(self):
        if self.path != "/api/analyze":
            return self.reply(404, {"error": "Unknown endpoint."})
        if not status["ready"]:
            return self.reply(503, status)
        if self.headers.get_content_type() != "video/mp4":
            return self.reply(415, {"error": "Choose an MP4 video."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 12 <= length <= MAX_SIZE:
            return self.reply(413, {"error": "Choose a nonempty MP4 up to 50 MB."})
        if not LOCK.acquire(blocking=False):
            return self.reply(429, {"error": "Another clip is being analyzed. Please retry shortly."})
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "clip.mp4"
                header = self.rfile.read(12)
                if header[4:8] != b"ftyp":
                    return self.reply(415, {"error": "This file is not an MP4 video."})
                with path.open("wb") as output:
                    output.write(header)
                    remaining = length - len(header)
                    while remaining:
                        data = self.rfile.read(min(remaining, 1024 * 1024))
                        if not data:
                            raise ValueError("Incomplete video")
                        output.write(data)
                        remaining -= len(data)
                result = analyze(path)
            self.reply(422 if "error" in result else 200, result)
        except (ValueError, cv2.error, OverflowError):
            self.reply(422, {"error": "Cannot decode this clip. Try an H.264 MP4 up to 1080p."})
        except (ConnectionError, TimeoutError):
            return
        except Exception:
            logging.exception("Inference failed")
            self.reply(500, {"error": "Analysis failed. Check the local API log."})
        finally:
            LOCK.release()


if __name__ == "__main__":
    model, status = initialize()
    print("Local inference on http://127.0.0.1:8765", status, flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
