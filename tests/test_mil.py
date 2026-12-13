"""Tests for max pooling, the metrics, the training loop and the leakage check."""

import pytest
import torch
from torch import nn

from src.evaluate import choose_threshold, predict_videos, video_metrics
from src.mil import VideoBag, bag_scores, encode_batch
from src.train import check_no_leakage, train_epoch


def test_resnet_averages_each_clips_frame_features():
    clips = torch.arange(12.0).reshape(2, 3, 2, 1, 1)
    model = nn.Flatten()
    features = encode_batch(model, clips, "resnet18")
    torch.testing.assert_close(features, torch.tensor([[0.5, 2.5, 4.5], [6.5, 8.5, 10.5]]))


def test_each_video_gets_the_score_of_its_best_clip():
    head = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.0], [1.0]]))  # score = the feature itself
    bags = [
        VideoBag("theft", 1, torch.tensor([[-2.0], [3.0], [-1.0]]), [(0, 2), (2, 4), (3, 5)]),
        VideoBag("normal", 0, torch.tensor([[-3.0], [-2.0]]), [(0, 2), (2, 4)]),
    ]
    torch.testing.assert_close(bag_scores(head, bags), torch.tensor([3.0, -2.0]))

    predictions = predict_videos(head, bags)
    assert (predictions[0].start_seconds, predictions[0].end_seconds) == (2, 4)
    metrics = video_metrics(predictions, choose_threshold(predictions))
    assert metrics["f1"] == metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == [[1, 0], [0, 1]]


def test_model_can_overfit_eight_videos():
    bags = [
        VideoBag(str(i), i % 2, torch.tensor([[float(2 * (i % 2) - 1)]]), [(0, 2)])
        for i in range(8)
    ]
    head = nn.Linear(1, 2)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.1, weight_decay=0)

    losses = [train_epoch(head, bags, optimizer, 4, epoch, 1.0) for epoch in range(1, 25)]
    assert losses[-1] < losses[0] / 10
    assert video_metrics(predict_videos(head, bags), 0.5)["f1"] == 1.0


def test_shared_group_is_rejected(tmp_path):
    train = tmp_path / "train.csv"
    val = tmp_path / "val.csv"
    train.write_text("path,label,group\na.mp4,1,shared\n")
    val.write_text("path,label,group\nb.mp4,1,shared\n")
    with pytest.raises(ValueError, match="share a group"):
        check_no_leakage(train, val)
