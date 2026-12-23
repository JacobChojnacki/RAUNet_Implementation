"""Saving a trained network in one file that is enough to use and to test it."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from raunet import models


@dataclass
class Weights:
    """A trained network.

    Attributes:
        network: The network, ready for use.
        image_size: Height and width of the images it was trained on.
        splits: Names of the images used for training and kept for testing, or None if unknown.
    """

    network: nn.Module
    image_size: int
    splits: dict[str, list[str]] | None


def save_weights(
    network: nn.Module,
    path: Path,
    image_size: int,
    splits: dict[str, list[str]] | None = None,
    options: dict[str, Any] | None = None,
) -> None:
    """Save a network. ``options`` are the arguments it was made with, if not the defaults."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": type(network).__name__,
            "options": options or {},
            "image_size": image_size,
            "splits": splits,
            "state_dict": {name: value.cpu() for name, value in network.state_dict().items()},
        },
        path,
    )


def load_weights(path: Path) -> Weights:
    """Rebuild the network saved by :func:`save_weights`."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    network = getattr(models, saved["model"])(**saved["options"])
    network.load_state_dict(saved["state_dict"])
    return Weights(network.eval(), saved["image_size"], saved["splits"])
