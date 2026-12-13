"""Grad-CAM: show which parts of a clip pushed the score toward shoplifting."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .data import CROP_SIZE, RESIZE_HEIGHT, RESIZE_WIDTH, clip_windows, preprocess_clip, read_frames
from .model import load_trained_model


def grad_cam(model, clip):
    """Return a heat map (frames, height, width) with values from 0 to 1."""
    saved = []
    hook = model.layer4.register_forward_hook(lambda module, inputs, output: saved.append(output))
    batch = clip.unsqueeze(0).requires_grad_(True)  # the frozen layers need a gradient path
    outputs = model(batch)
    hook.remove()
    features = saved[0]  # (1, channels, time, height, width)
    gradients = torch.autograd.grad(outputs[0, 1] - outputs[0, 0], features)[0]
    weights = gradients.mean(dim=(2, 3, 4), keepdim=True)  # how much each channel matters
    heat = F.relu((weights * features).sum(dim=1, keepdim=True))
    heat = F.interpolate(heat, size=clip.shape[1:], mode="trilinear", align_corners=False)
    heat = heat[0, 0].detach().cpu()
    return heat / heat.max() if heat.max() > 0 else heat


def overlay(frames, heat):
    """Put eight frames on the top row and the same frames with heat below."""
    top = (RESIZE_HEIGHT - CROP_SIZE) // 2
    left = (RESIZE_WIDTH - CROP_SIZE) // 2
    frames = frames[:, top:top + CROP_SIZE, left:left + CROP_SIZE]  # what the model saw
    plain, colored = [], []
    for index in range(0, len(frames), 2):
        image = cv2.cvtColor(frames[index], cv2.COLOR_RGB2BGR)
        colors = cv2.applyColorMap(np.uint8(255 * heat[index].numpy()), cv2.COLORMAP_JET)
        plain.append(image)
        colored.append(cv2.addWeighted(image, 0.6, colors, 0.4, 0))
    return np.vstack([np.hstack(plain), np.hstack(colored)])


def best_window(model, path, device):
    """Return the frames, input and probability of the most suspicious window."""
    fps, windows = clip_windows(path)
    best = None
    for start, end in windows:
        frames = read_frames(path, start, end)
        clip = preprocess_clip(frames).to(device)
        with torch.no_grad():
            outputs = model(clip.unsqueeze(0))
        probability = (outputs[0, 1] - outputs[0, 0]).sigmoid().item()
        if best is None or probability > best[2]:
            best = frames, clip, probability, start / fps, end / fps
    return best


def main():
    """Save one Grad-CAM picture for each video given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--checkpoint", type=Path, default=Path("data/mil-r3d18/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("data/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_trained_model(args.checkpoint, device)
    for video in args.videos:
        frames, clip, probability, start, end = best_window(model, video, device)
        path = args.output / f"gradcam_{video.stem}.png"
        cv2.imwrite(str(path), overlay(frames, grad_cam(model, clip)))
        print(f"{video.name}: probability={probability:.4f} at {start:.1f}-{end:.1f} s -> {path}")


if __name__ == "__main__":
    main()
