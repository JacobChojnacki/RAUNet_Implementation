"""Residual Attention U-Net."""

from collections.abc import Sequence

from torch import Tensor, nn

from raunet.models.blocks import ConvBlock, DecoderStage


class RAUNet(nn.Module):
    """U-Net with residual blocks, dilated convolutions and attention gates.

    ``residual=False`` gives an Attention U-Net. With ``attention=False`` as well, it is a plain
    U-Net, so the effect of each part can be measured.

    Args:
        in_channels: Channels of the image.
        out_channels: Number of masks to predict.
        channels: Width of each resolution level, from the image down to the bottleneck.
        dilations: Kernel spacing of the encoder at each level.
        dropout: Dropout in the encoder blocks.
        decoder_dropout: Dropout in the decoder blocks.
        residual: Use shortcuts in the blocks.
        attention: Use attention gates on the skip connections.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: Sequence[int] = (16, 64, 64, 128, 256),
        dilations: Sequence[int] = (1, 1, 2, 3, 4),
        dropout: float = 0.2,
        decoder_dropout: float = 0.1,
        residual: bool = True,
        attention: bool = True,
    ) -> None:
        super().__init__()
        if len(channels) != len(dilations):
            raise ValueError("channels and dilations must have the same length")
        self.stride = 2 ** (len(channels) - 1)

        widths = [in_channels, *channels]
        self.encoder = nn.ModuleList(
            ConvBlock(widths[i], widths[i + 1], dilation, dropout, residual)
            for i, dilation in enumerate(dilations)
        )
        self.pool = nn.MaxPool2d(2)
        self.decoder = nn.ModuleList(
            DecoderStage(channels[i + 1], channels[i], decoder_dropout, residual, attention)
            for i in reversed(range(len(channels) - 1))
        )
        self.head = nn.Conv2d(channels[0], out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Return one logit per pixel, at the resolution of the input."""
        return self.forward_with_attention(x)[0]

    def forward_with_attention(self, x: Tensor) -> tuple[Tensor, list[Tensor]]:
        """Return the logits and the attention weights, from the coarsest level to the finest."""
        if x.shape[-1] % self.stride or x.shape[-2] % self.stride:
            raise ValueError(f"image sides must be divisible by {self.stride}, got {x.shape[-2:]}")

        skips = []
        for level, block in enumerate(self.encoder):
            x = block(self.pool(x) if level else x)
            skips.append(x)
        skips.pop()

        attention = []
        for stage in self.decoder:
            x, weights = stage(x, skips.pop())
            if weights is not None:
                attention.append(weights)
        return self.head(x), attention
