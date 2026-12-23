import numpy as np
import pytest
import torch

from raunet.evaluation.metrics import bootstrap_interval, dice_per_image, iou_per_image


def test_scores_of_known_overlap():
    prediction, mask = torch.zeros(2, 1, 4, 4), torch.zeros(2, 1, 4, 4)
    prediction[0, 0, :2] = 1  # 8 pixels
    mask[0, 0, 1:3] = 1  # 8 pixels, 4 of them shared
    assert dice_per_image(prediction, mask).tolist() == [0.5, 1.0]
    assert iou_per_image(prediction, mask).tolist() == pytest.approx([1 / 3, 1.0])


def test_bootstrap_interval_contains_the_mean():
    values = np.random.default_rng(0).normal(0.7, 0.1, 200)
    low, high = bootstrap_interval(lambda index: float(values[index].mean()), len(values))
    assert low < values.mean() < high
    assert high - low == pytest.approx(4 * 0.1 / np.sqrt(200), rel=0.2)
