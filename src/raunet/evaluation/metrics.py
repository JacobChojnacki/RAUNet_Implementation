"""Scores for single images and their uncertainty."""

from collections.abc import Callable

import numpy as np
from torch import Tensor


def _areas(prediction: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    prediction, mask = prediction.flatten(1).bool(), mask.flatten(1).bool()
    return (prediction & mask).sum(1).float(), (prediction.sum(1) + mask.sum(1)).float()


def dice_per_image(prediction: Tensor, mask: Tensor) -> Tensor:
    """Dice of each image in the batch. Two empty masks agree perfectly and score 1."""
    intersection, total = _areas(prediction, mask)
    return (2 * intersection / total.clamp(min=1)).where(total > 0, 1.0)


def iou_per_image(prediction: Tensor, mask: Tensor) -> Tensor:
    """Intersection over union of each image in the batch. Two empty masks score 1."""
    intersection, total = _areas(prediction, mask)
    return (intersection / (total - intersection).clamp(min=1)).where(total > 0, 1.0)


def bootstrap_interval(
    statistic: Callable[[np.ndarray], float], size: int, repeats: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% confidence interval from drawing ``size`` images with replacement many times.

    ``statistic`` receives the drawn indices and returns the score for them.
    """
    generator = np.random.default_rng(seed)
    scores = [statistic(generator.integers(size, size=size)) for _ in range(repeats)]
    low, high = np.nanpercentile(scores, [2.5, 97.5])
    return float(low), float(high)
