"""Verify fixed splits with a small synthetic video inventory."""

import csv
from itertools import combinations

import pytest

from src.make_splits import Video, assign_groups, read_groups, write_csvs


def test_saved_splits_keep_paths_and_groups_disjoint(tmp_path):
    """Verify the files on disk are complete, balanced, and group-disjoint."""
    videos = [
        Video(f"{label}/{index}.mp4", label, f"session-{index}")
        for index in range(20)
        for label in (0, 1)
    ]
    splits = assign_groups(videos, seed=42)
    assert splits == assign_groups(list(reversed(videos)), seed=42)
    write_csvs(tmp_path, splits)

    saved = {}
    for name, expected_count in {"train": 28, "val": 6, "test": 6}.items():
        with (tmp_path / f"{name}.csv").open(newline="", encoding="utf-8") as file:
            saved[name] = list(csv.DictReader(file))
        assert len(saved[name]) == expected_count
        assert {row["label"] for row in saved[name]} == {"0", "1"}

    assert {row["path"] for rows in saved.values() for row in rows} == {
        video.path for video in videos
    }
    for left, right in combinations(saved.values(), 2):
        for field in ("path", "group"):
            assert {row[field] for row in left}.isdisjoint(row[field] for row in right)


def test_missing_group_blocks_splitting(tmp_path):
    """Reject placeholders even when the dataset inventory is complete."""
    write_csvs(tmp_path, {"groups": [Video("Normal/1.mp4", 0, "")]})
    with pytest.raises(ValueError, match="still need a group ID"):
        read_groups(tmp_path / "groups.csv", {"Normal/1.mp4": 0})


def test_fewer_than_three_mixed_groups_blocks_fixed_split():
    """Report that two groups cannot supply both classes to three splits."""
    videos = [
        Video(f"{label}/{group}.mp4", label, group)
        for group in ("a", "b")
        for label in (0, 1)
    ]
    with pytest.raises(ValueError, match="Too few groups"):
        assign_groups(videos, seed=42)


def test_existing_split_is_preserved(tmp_path):
    """Preserve a saved split and clean up writes from a failed run."""
    existing = Video("Normal/old.mp4", 0, "old")
    write_csvs(tmp_path, {"val": [existing]})
    before = (tmp_path / "val.csv").read_bytes()
    with pytest.raises(FileExistsError):
        write_csvs(tmp_path, {"train": [], "val": []})
    assert list(tmp_path.iterdir()) == [tmp_path / "val.csv"]
    assert (tmp_path / "val.csv").read_bytes() == before
