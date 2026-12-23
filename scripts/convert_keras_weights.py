# /// script
# requires-python = ">=3.12"
# dependencies = ["h5py", "raunet"]
#
# [tool.uv.sources]
# raunet = { path = "..", editable = true }
# ///
"""Copy the weights trained in 2022 with TensorFlow into the PyTorch networks.

The original files are in the git history:

    git show 161eb43:model/Attention_Residual_Unet_29_excel.h5 > segmentation.h5
    git show 161eb43:model/classification_model_images.h5 > classification.h5
    uv run scripts/convert_keras_weights.py segmentation.h5 classification.h5 weights
"""

import argparse
import re
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from raunet.data import CLASS_NAMES, scan_busi
from raunet.models import DualPathClassifier, RAUNet
from raunet.models.blocks import AttentionGate, ConvBlock
from raunet.weights import save_weights

# Order of the classes in the original code.
KERAS_CLASSES = ("benign", "malignant", "normal")


class KerasFile:
    """Hands out the layers of each kind in the order in which the original code made them."""

    def __init__(self, path: Path) -> None:
        with h5py.File(path) as file:
            groups = file["model_weights"]
            self.layers = {
                name: {
                    key.split(":")[0]: np.asarray(value)
                    for key, value in groups[name][name].items()
                }
                for name in groups
                if name in groups[name]
            }
        self._queues = {
            kind: self._ordered(kind)
            for kind in ("conv2d", "conv2d_transpose", "batch_normalization", "attention")
        }

    def _ordered(self, kind: str) -> Iterator[str]:
        names = [name for name in self.layers if re.fullmatch(rf"{kind}(_\d+)?", name)]
        return iter(sorted(names, key=lambda name: int(name.removeprefix(kind).strip("_") or 0)))

    def fill(self, layer: nn.Module, kind: str) -> None:
        """Copy the next layer of this kind into ``layer``."""
        source = self.layers[next(self._queues[kind])]
        if isinstance(layer, nn.BatchNorm2d):
            values = {
                "weight": source["gamma"],
                "bias": source["beta"],
                "running_mean": source["moving_mean"],
                "running_var": source["moving_variance"],
            }
        else:
            # Keras stores height, width, channels; PyTorch wants the channels first.
            values = {"weight": source["kernel"].transpose(3, 2, 0, 1), "bias": source["bias"]}
        for name, value in values.items():
            target = getattr(layer, name)
            if target.shape != value.shape:
                raise ValueError(f"{kind}: {tuple(target.shape)} does not fit {value.shape}")
            target.data.copy_(torch.from_numpy(value))

    def finished(self) -> bool:
        """Whether every layer has been used."""
        return all(next(queue, None) is None for queue in self._queues.values())


def fill_block(block: ConvBlock, source: KerasFile) -> None:
    """Copy one residual block."""
    for part in (block.body[0], block.body[3]):
        source.fill(part[0], "conv2d")
        source.fill(part[1], "batch_normalization")
    source.fill(block.shortcut, "conv2d")


def fill_gate(gate: AttentionGate, source: KerasFile) -> None:
    """Copy one attention gate."""
    source.fill(gate.gate_proj[0], "conv2d")
    source.fill(gate.gate_proj[1], "batch_normalization")
    source.fill(gate.skip_proj, "conv2d")
    source.fill(gate.gate_proj[3], "conv2d")
    source.fill(gate.gate_proj[4], "conv2d_transpose")
    source.fill(gate.score[1], "conv2d")
    source.fill(gate.out[0], "attention")
    source.fill(gate.out[1], "batch_normalization")


def convert_segmentation(path: Path) -> RAUNet:
    """Rebuild the segmentation network."""
    source, network = KerasFile(path), RAUNet()
    for block in network.encoder:
        fill_block(block, source)
    for stage in network.decoder:
        fill_gate(stage.gate, source)
        source.fill(stage.up, "conv2d_transpose")
        fill_block(stage.block, source)
    source.fill(network.head, "conv2d")
    if not source.finished():
        raise ValueError("some layers were not copied")
    return network


def convert_classification(path: Path) -> DualPathClassifier:
    """Rebuild the classifier, with the classes in the order used by this package."""
    source, network = KerasFile(path), DualPathClassifier()
    fill_block(network.fine, source)
    fill_block(network.wide, source)
    for stage in network.encoder:
        fill_block(stage[1], source)
    if not source.finished():
        raise ValueError("some layers were not copied")

    dense = source.layers["dense_1"]
    channels = network.encoder[-1][1].shortcut.out_channels
    order = [KERAS_CLASSES.index(name) for name in CLASS_NAMES]
    kernel = dense["kernel"].reshape(-1, channels, len(order))  # position, channel, class
    linear = network.head[-1]
    linear.weight.data = torch.from_numpy(
        kernel.transpose(2, 1, 0).reshape(len(order), -1)[order].copy()
    )
    linear.bias.data = torch.from_numpy(dense["bias"][order].copy())
    return network


def original_split(data_dir: Path) -> dict[str, list[str]]:
    """Repeat the split of the classifier's data, which had a fixed seed. 78 images are for tests.

    The split for segmentation had no seed, so it cannot be repeated.
    """
    samples = {sample.name: sample for sample in scan_busi(data_dir)}
    names = sorted(
        samples,
        key=lambda name: (KERAS_CLASSES.index(name.split()[0]), int(name.split("(")[1][:-1])),
    )
    train, test = train_test_split(names, test_size=0.10, shuffle=True, random_state=1)
    return {"train": train, "test": test}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segmentation", type=Path)
    parser.add_argument("classification", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/Dataset_BUSI_with_GT"))
    args = parser.parse_args()

    save_weights(
        convert_segmentation(args.segmentation), args.output / "segmentation.pt", image_size=128
    )
    save_weights(
        convert_classification(args.classification),
        args.output / "classification.pt",
        image_size=128,
        splits=original_split(args.data_dir),
    )


if __name__ == "__main__":
    main()
