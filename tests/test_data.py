"""Tests for the video loading code, using a small generated video."""

import cv2
import numpy as np
import pytest
import torch

from src.data import R3D_MEAN, R3D_STD, clip_windows, preprocess_clip, read_frames, video_clips
from src.finetune import score_clips


@pytest.fixture
def video(tmp_path):
    """40 frames at 8 fps: red on the left, blue on the right, green grows over time."""
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (96, 72))
    for index in range(40):
        frame = np.empty((72, 96, 3), dtype=np.uint8)
        frame[:, :48] = (20, index * 5, 230)  # OpenCV order is blue, green, red
        frame[:, 48:] = (220, index * 5, 30)
        writer.write(frame)
    writer.release()
    return path


def test_windows_cover_the_whole_video(video):
    fps, windows = clip_windows(video)
    assert fps == 8
    assert windows == [(0, 16), (16, 32), (24, 40)]


def test_frames_become_a_normalized_rgb_tensor(video):
    clip = preprocess_clip(read_frames(video, 16, 32))  # green starts at 16 * 5 = 80 here
    assert clip.shape == (3, 16, 112, 112)

    # Undo the normalization and check that the left side really is red.
    pixel = (clip[:, 0, 56, 12] * torch.tensor(R3D_STD) + torch.tensor(R3D_MEAN)) * 255
    torch.testing.assert_close(pixel, torch.tensor([230.0, 80.0, 20.0]), rtol=0, atol=5)


def test_resnet_uses_imagenet_normalization(video):
    clip = preprocess_clip(read_frames(video, 16, 32), model_name="resnet18")
    pixel = clip[:, 0, 56, 12]
    rgb = (pixel * torch.tensor([0.229, 0.224, 0.225]) + torch.tensor([0.485, 0.456, 0.406])) * 255
    torch.testing.assert_close(rgb, torch.tensor([230.0, 80.0, 20.0]), rtol=0, atol=5)


def test_short_window_repeats_frames_in_order(video):
    frames = read_frames(video, 2, 4)
    assert frames.shape == (16, 128, 171, 3)
    assert np.all(frames[:8] == frames[0])
    assert np.all(frames[8:] == frames[-1])
    assert frames[0, 64, 21, 1] < frames[-1, 64, 21, 1]


def test_training_uses_the_same_crop_and_flip_on_every_frame(monkeypatch):
    frame = np.zeros((128, 171, 3), dtype=np.uint8)
    frame[:, :, 0] = np.arange(171)
    frame[:, :, 1] = np.arange(128)[:, None]
    frames = np.stack([frame] * 16)

    # Replace the random functions so we know the crop position and that it flips.
    choices = iter((torch.tensor(5), torch.tensor(7)))
    monkeypatch.setattr(torch, "randint", lambda *args: next(choices))
    monkeypatch.setattr(torch, "rand", lambda *args: torch.tensor(0.25))
    clip = preprocess_clip(frames, training=True)

    mean = torch.tensor(R3D_MEAN).view(3, 1, 1, 1)
    std = torch.tensor(R3D_STD).view(3, 1, 1, 1)
    pixels = ((clip * std + mean) * 255).round().permute(1, 2, 3, 0).numpy()
    expected = frame[5:117, 7:119][:, ::-1]
    np.testing.assert_array_equal(pixels, np.stack([expected] * 16))


def test_stage2_scores_all_generated_windows_without_gradients(video):
    clips, windows = video_clips(video)
    model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool3d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2))
    scores = score_clips(model, clips, "cpu")
    outputs = model(clips)
    assert windows == [(0, 2), (2, 4), (3, 5)]
    assert not scores.requires_grad
    torch.testing.assert_close(scores, outputs[:, 1] - outputs[:, 0])
