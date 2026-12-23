"""Image classifier built from the encoder of RAUNet."""

from collections.abc import Sequence
from itertools import pairwise

import torch
from torch import Tensor, nn

from raunet.models.blocks import ConvBlock


class DualPathClassifier(nn.Module):
    """Two parallel first blocks, one with fine and one with wide kernels, then a shared encoder.

    Args:
        in_channels: Channels of the image.
        num_classes: Number of classes.
        image_size: Height and width of the images.
        channels: Width of each resolution level.
        dropout: Dropout in the encoder and before the last layer.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        image_size: int = 128,
        channels: Sequence[int] = (32, 64, 96, 128, 160),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.fine = ConvBlock(in_channels, channels[0], dilation=1)
        self.wide = ConvBlock(in_channels, channels[0], dilation=2)
        widths = [2 * channels[0], *channels[1:]]
        self.encoder = nn.Sequential(
            *(
                nn.Sequential(nn.MaxPool2d(2), ConvBlock(before, after, dropout=dropout))
                for before, after in pairwise(widths)
            )
        )
        side = image_size // 2 ** (len(channels) - 1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1] * side**2, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return one logit per class."""
        return self.head(self.encoder(torch.cat([self.fine(x), self.wide(x)], dim=1)))
