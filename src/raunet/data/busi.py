"""The Breast Ultrasound Images dataset (Al-Dhabyani et al., 2020) as files and tensors."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import tv_tensors

CLASS_NAMES = ("normal", "benign", "malignant")

Transform = Callable[[tv_tensors.Image, tv_tensors.Mask], tuple[Tensor, Tensor]]


class Item(TypedDict):
    """What the dataset returns for one image."""

    image: Tensor
    mask: Tensor
    label: int
    name: str


@dataclass(frozen=True)
class Sample:
    """One ultrasound image, its outlines (an image can show several tumours) and its class."""

    image: Path
    masks: tuple[Path, ...]
    label: int

    @property
    def name(self) -> str:
        """File name without the extension, for example ``benign (12)``."""
        return self.image.stem


def scan_busi(root: Path) -> list[Sample]:
    """List every image under ``root``, which holds the folders normal, benign and malignant.

    The masks of ``benign (12).png`` are ``benign (12)_mask.png``, ``benign (12)_mask_1.png``...
    """
    samples = []
    for label, class_name in enumerate(CLASS_NAMES):
        folder = root / class_name
        if not folder.is_dir():
            raise FileNotFoundError(
                f"No folder {folder}. Download the dataset first, see 'Data' in the README."
            )
        for image in sorted(folder.glob("*.png")):
            if "_mask" in image.stem:
                continue
            masks = tuple(sorted(folder.glob(f"{image.stem}_mask*.png")))
            samples.append(Sample(image, masks, label))
    return samples


def load_image(path: Path, size: int) -> tv_tensors.Image:
    """Read an image as greyscale and resize it to a square with values from 0 to 1."""
    with Image.open(path) as file:
        grey = file.convert("L").resize((size, size), Image.Resampling.BICUBIC)
    return tv_tensors.Image(torch.from_numpy(np.array(grey, dtype=np.float32) / 255)[None])


def load_mask(paths: Sequence[Path], size: int) -> tv_tensors.Mask:
    """Join all outlines of an image into one mask of zeros and ones."""
    mask = np.zeros((size, size), dtype=bool)
    for path in paths:
        with Image.open(path) as file:
            outline = file.convert("L").resize((size, size), Image.Resampling.BICUBIC)
        mask |= np.array(outline) > 127
    return tv_tensors.Mask(torch.from_numpy(mask.astype(np.float32))[None])


class BusiDataset(Dataset[Item]):
    """Images, masks and labels, kept in memory after the first read."""

    def __init__(
        self, samples: Sequence[Sample], size: int = 128, transform: Transform | None = None
    ) -> None:
        self.samples = list(samples)
        self.size = size
        self.transform = transform
        self._cache: dict[int, tuple[tv_tensors.Image, tv_tensors.Mask]] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Item:
        sample = self.samples[index]
        if index not in self._cache:
            self._cache[index] = (
                load_image(sample.image, self.size),
                load_mask(sample.masks, self.size),
            )
        image, mask = self._cache[index]
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        return Item(
            image=image.as_subclass(Tensor),
            mask=mask.as_subclass(Tensor),
            label=sample.label,
            name=sample.name,
        )
