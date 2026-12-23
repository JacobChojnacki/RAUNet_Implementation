"""Building blocks shared by the networks."""

import torch
from torch import Tensor, nn


def conv_bn(in_channels: int, out_channels: int, dilation: int = 1) -> nn.Sequential:
    """3x3 convolution that keeps the image size, followed by batch normalisation."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation),
        nn.BatchNorm2d(out_channels, eps=1e-3),
    )


class ConvBlock(nn.Module):
    """Two convolutions, with an optional shortcut around them.

    Args:
        in_channels: Channels of the input.
        out_channels: Channels of the output.
        dilation: Spacing of the convolution kernel. Larger values see a wider area.
        dropout: Dropout between the convolutions.
        residual: Add the input to the output, as in ResNet.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int = 1,
        dropout: float = 0.0,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.body = nn.Sequential(
            conv_bn(in_channels, out_channels, dilation),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            conv_bn(out_channels, out_channels, dilation),
        )
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1) if residual else None
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the block."""
        out = self.body(x)
        if self.shortcut is not None:
            out = out + self.shortcut(x)
        return self.activation(out)


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al., 2018, https://arxiv.org/abs/1804.03999).

    The coarser decoder features (``gate``) decide which places of the encoder features
    (``skip``) are passed on.
    """

    def __init__(self, skip_channels: int, gate_channels: int) -> None:
        super().__init__()
        self.gate_proj = nn.Sequential(
            nn.Conv2d(gate_channels, skip_channels, 1),
            nn.BatchNorm2d(skip_channels, eps=1e-3),
            nn.ReLU(inplace=True),
            nn.Conv2d(skip_channels, skip_channels, 1),
            nn.ConvTranspose2d(skip_channels, skip_channels, 3, padding=1),
        )
        self.skip_proj = nn.Conv2d(skip_channels, skip_channels, 2, stride=2)
        self.score = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(skip_channels, 1, 1),
            nn.Sigmoid(),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )
        self.out = nn.Sequential(
            nn.Conv2d(skip_channels, skip_channels, 1), nn.BatchNorm2d(skip_channels, eps=1e-3)
        )

    def forward(self, skip: Tensor, gate: Tensor) -> tuple[Tensor, Tensor]:
        """Return the weighted ``skip`` and the weights, one value from 0 to 1 per pixel."""
        weights = self.score(self.gate_proj(gate) + self.skip_proj(skip))
        return self.out(skip * weights), weights


class DecoderStage(nn.Module):
    """Double the resolution, join the encoder features and refine the result."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        residual: bool = True,
        attention: bool = True,
    ) -> None:
        super().__init__()
        self.gate = AttentionGate(out_channels, in_channels) if attention else None
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.block = ConvBlock(2 * out_channels, out_channels, dropout=dropout, residual=residual)

    def forward(self, x: Tensor, skip: Tensor) -> tuple[Tensor, Tensor | None]:
        """Return the new features and the attention weights, if the stage has a gate."""
        weights = None
        if self.gate is not None:
            skip, weights = self.gate(skip, gate=x)
        return self.block(torch.cat([self.up(x), skip], dim=1)), weights
