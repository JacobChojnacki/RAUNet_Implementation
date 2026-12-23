"""Losses for segmentation. All take logits and masks of zeros and ones."""

from torch import Tensor, nn
from torch.nn import functional as F


class JaccardLoss(nn.Module):
    """One minus the overlap (IoU) of the whole batch, with probabilities instead of a cut-off."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        """Compute the loss."""
        probability = logits.sigmoid()
        intersection = (probability * target).sum()
        union = probability.sum() + target.sum() - intersection
        return 1 - (intersection + self.smooth) / (union + self.smooth)


class DiceBCELoss(nn.Module):
    """Dice loss of the whole batch plus cross-entropy of each pixel.

    Cross-entropy gives a useful signal on images without a tumour, where Dice has none.
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        """Compute the loss."""
        probability = logits.sigmoid()
        intersection = (probability * target).sum()
        dice = (2 * intersection + self.smooth) / (probability.sum() + target.sum() + self.smooth)
        return 1 - dice + F.binary_cross_entropy_with_logits(logits, target)
