"""Checks for the error list, Grad-CAM and the demo windows. No dataset needed."""

import numpy as np
import pytest
import torch
from torch import nn

from src.check_overlap import group_videos, shared_fraction
from src.demo import frame_scores, sliding_windows
from src.errors import find_errors
from src.final_run import run_split
from src.gradcam import grad_cam


class TinyModel(nn.Module):
    """A frozen one-layer stand-in with the same layer4 and fc names as R3D-18."""

    def __init__(self):
        super().__init__()
        self.layer4 = nn.Conv3d(3, 4, 3, stride=2, padding=1)
        self.fc = nn.Linear(4, 2)
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, batch):
        return self.fc(self.layer4(batch).mean(dim=(2, 3, 4)))


def test_find_errors_separates_false_alarms_from_misses():
    rows = [{"label": label, "predicted_label": predicted}
            for label, predicted in (("0", "1"), ("1", "0"), ("1", "1"), ("0", "0"))]
    false_alarms, missed = find_errors(rows)
    assert false_alarms == [rows[0]]
    assert missed == [rows[1]]


def test_grad_cam_matches_the_clip_size_even_with_a_frozen_model():
    torch.manual_seed(0)
    heat = grad_cam(TinyModel(), torch.rand(3, 16, 32, 32))
    assert heat.shape == (16, 32, 32)
    assert 0 <= heat.min() and heat.max() <= 1


def test_sliding_windows_overlap_and_reach_the_end():
    assert sliding_windows(95, 30, 1.0) == [(0, 60), (30, 90), (35, 95)]
    assert sliding_windows(40, 30, 1.0) == [(0, 40)]


def test_each_frame_takes_the_highest_covering_score():
    assert frame_scores(4, [(0, 3), (1, 4)], [0.2, 0.9]) == [0.2, 0.9, 0.9, 0.9]


def test_shared_footage_is_found_even_when_cut_at_a_different_time():
    random = np.random.default_rng(0)
    recording = random.integers(0, 256, (80, 120, 160), dtype=np.uint8)
    other = random.integers(0, 256, (60, 120, 160), dtype=np.uint8)
    assert shared_fraction(recording[:60], recording[20:]) > 0.6
    assert shared_fraction(recording[:60], other) == 0.0


def test_videos_linked_in_a_chain_share_one_group():
    pairs = [("B", "C", 0.9), ("A", "B", 0.6)]
    assert group_videos(["A", "B", "C", "D"], pairs) == {"A": "a", "B": "a", "C": "a", "D": "d"}


def test_final_run_refuses_to_overwrite_an_earlier_one(tmp_path):
    (tmp_path / "final-val").mkdir()
    with pytest.raises(SystemExit):
        run_split(tmp_path / "best.pt", "val", tmp_path)
