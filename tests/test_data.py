"""Test the clip loader with generated video frames and fixed source splits."""

import cv2
import numpy as np
import pytest
import torch

from src.data import Clip, R3D_MEAN, R3D_STD, VideoClipDataset, preprocess_clip, read_rgb_clip


@pytest.fixture
def video(tmp_path):
    """Encode a color and time pattern in a real video file."""
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (96, 72))
    assert writer.isOpened()
    try:
        for index in range(40):
            frame = np.empty((72, 96, 3), dtype=np.uint8)
            frame[:, :48] = (20, index * 5, 230)
            frame[:, 48:] = (220, index * 5, 30)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_normal_windows_have_deterministic_rgb_tensors(video):
    """Check fixed Normal windows, RGB ordering, normalization, and tensor shape."""
    split = video.parent / "val.csv"
    split.write_text("path,label,group\nsample.avi,0,source-1\n", encoding="utf-8")
    dataset = VideoClipDataset(video.parent, split)
    assert [(clip.start_frame, clip.end_frame) for clip in dataset.clips] == [(0, 16), (16, 32)]
    tensor, label = dataset[1]
    assert label == 0
    assert tensor.shape == (3, 16, 112, 112) and tensor.dtype == torch.float32
    torch.testing.assert_close(tensor, dataset[1][0], rtol=0, atol=0)

    red_pixel = (tensor[:, 0, 56, 12] * torch.tensor(R3D_STD) + torch.tensor(R3D_MEAN)) * 255
    blue_pixel = (tensor[:, 0, 56, 100] * torch.tensor(R3D_STD) + torch.tensor(R3D_MEAN)) * 255
    torch.testing.assert_close(red_pixel, torch.tensor([230., 80., 20.]), rtol=0, atol=5)
    torch.testing.assert_close(blue_pixel, torch.tensor([30., 80., 220.]), rtol=0, atol=5)


def test_short_clip_repeats_frames_in_time_order(video):
    """Keep the expected frame count while retaining both ends of a short interval."""
    frames = read_rgb_clip(Clip(video, 2, 4, 0))
    assert frames.shape == (16, 128, 171, 3)
    assert np.all(frames[:8] == frames[0])
    assert np.all(frames[8:] == frames[-1])
    assert frames[0, 64, 21, 1] < frames[-1, 64, 21, 1]


def test_positive_windows_are_required_and_converted_to_frames(video):
    """Load only a source's reviewed intervals and reject unsafe annotations."""
    split = video.parent / "train.csv"
    split.write_text("path,label,group\nsample.avi,1,source-1\n", encoding="utf-8")
    annotations = video.parent / "positive_windows.csv"
    header = "path,start_seconds,end_seconds\n"
    annotations.write_text(header + "sample.avi,,\nother.avi,0,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1 positive source videos need reviewed windows"):
        VideoClipDataset(video.parent, split, annotations)

    annotations.write_text(header + "sample.avi,1,3\nother.avi,0,2\n", encoding="utf-8")
    dataset = VideoClipDataset(video.parent, split, annotations)
    assert dataset.clips == [Clip(video.resolve(), 8, 24, 1)]
    assert dataset[0][1] == 1

    annotations.write_text(header + "sample.avi,4,6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside sample.avi"):
        VideoClipDataset(video.parent, split, annotations)


def test_training_shares_crop_and_flip_across_frames(monkeypatch):
    """Force known augmentation choices and verify the transform in every frame."""
    frame = np.zeros((128, 171, 3), dtype=np.uint8)
    frame[:, :, 0] = np.arange(171)
    frame[:, :, 1] = np.arange(128)[:, None]
    clip = np.repeat(frame[None, ...], 16, axis=0)

    choices = iter((torch.tensor(5), torch.tensor(7)))
    monkeypatch.setattr(torch, "randint", lambda *args: next(choices))
    monkeypatch.setattr(torch, "rand", lambda *args: torch.tensor(0.25))
    tensor = preprocess_clip(clip, training=True)

    expected = frame[5:117, 7:119][:, ::-1]
    mean = torch.tensor(R3D_MEAN).view(3, 1, 1, 1)
    std = torch.tensor(R3D_STD).view(3, 1, 1, 1)
    rgb = ((tensor * std + mean) * 255).round().permute(1, 2, 3, 0).numpy()
    np.testing.assert_array_equal(rgb, np.broadcast_to(expected, (16, 112, 112, 3)))


def test_video_label_mode_covers_the_end_of_a_positive_source(video):
    """MIL windows include the end of a positive source and need no timestamps."""
    split = video.parent / "train.csv"
    split.write_text("path,label,group\nsample.avi,1,source-1\n", encoding="utf-8")
    dataset = VideoClipDataset(video.parent, split, video_labels_only=True)
    assert [(item.start_frame, item.end_frame) for item in dataset.clips] == [
        (0, 16), (16, 32), (24, 40),
    ]
    assert all(item.label == 1 for item in dataset.clips)
