"""Tests for the train/validation/test splits."""

from itertools import combinations

import pytest

from src.data import read_split
from src.make_splits import assign_groups, write_splits


def test_code_reproduces_the_saved_splits():
    splits = assign_groups(read_split("splits/groups.csv"), seed=42)
    for name, videos in splits.items():
        assert videos == read_split(f"splits/{name}.csv")


def test_saved_splits_share_no_video_or_group():
    saved = [read_split(f"splits/{name}.csv") for name in ("train", "val", "test")]
    for first, second in combinations(saved, 2):
        for column in ("path", "group"):
            assert {row[column] for row in first}.isdisjoint(row[column] for row in second)


def test_saved_split_is_not_overwritten(tmp_path):
    write_splits(tmp_path, {"val": []})
    with pytest.raises(FileExistsError):
        write_splits(tmp_path, {"val": []})
