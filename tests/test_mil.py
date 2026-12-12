"""Check source-level pooling, video metrics, and a tiny head overfit."""

import pytest
import torch
from torch import nn

from src.evaluate import choose_threshold, predict_videos, video_metrics
from src.mil import VideoBag, bag_scores
from src.train import check_split_boundaries, train_epoch


def test_pooling_selects_the_highest_score_within_each_source():
    """An early positive window or a long bag must not affect another video's score."""
    head = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.0], [1.0]]))
    bags = [
        VideoBag("positive", 1, torch.tensor([[-2.0], [3.0], [-1.0]]), [(0, 2), (2, 4), (3, 5)]),
        VideoBag("normal", 0, torch.tensor([[-3.0], [-2.0]]), [(0, 2), (2, 4)]),
    ]
    torch.testing.assert_close(bag_scores(head, bags), torch.tensor([3.0, -2.0]))
    predictions = predict_videos(head, bags)
    assert (predictions[0].start_seconds, predictions[0].end_seconds) == (2, 4)
    threshold = choose_threshold(predictions)
    metrics = video_metrics(predictions, threshold)
    assert metrics["f1"] == metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == [[1, 0], [0, 1]]


def test_head_overfits_eight_separable_bags():
    """Overfit a tiny feature fixture as a check on the training loop."""
    bags = [
        VideoBag(str(index), index % 2, torch.tensor([[float(2 * (index % 2) - 1)]]), [(0, 2)])
        for index in range(8)
    ]
    head = nn.Linear(1, 2)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.1, weight_decay=0)
    first = train_epoch(head, bags, optimizer, batch_size=4, seed=1, positive_weight=1)
    for epoch in range(2, 25):
        last = train_epoch(head, bags, optimizer, batch_size=4, seed=epoch, positive_weight=1)
    assert last < first / 10
    assert video_metrics(predict_videos(head, bags), 0.5)["f1"] == 1.0


def test_distinct_source_paths_can_still_leak_a_group(tmp_path):
    """Prevent a shared group from entering training and validation together."""
    train = tmp_path / "train.csv"
    val = tmp_path / "val.csv"
    train.write_text("path,label,group\na.mp4,1,shared\n", encoding="utf-8")
    val.write_text("path,label,group\nb.mp4,1,shared\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must not share a group"):
        check_split_boundaries(train, val)
