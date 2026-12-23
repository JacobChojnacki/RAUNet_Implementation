"""Finding repeated images.

The dataset contains many copies of the same image, some of them in two classes at once
(Pawłowska et al., 2023, https://doi.org/10.1016/j.dib.2023.109247). If copies end up on both
sides of a train/test split, the test score is too good to be true.
"""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from raunet.data.busi import Sample

THUMBNAIL = 32

# Chosen by eye: pairs above it are the same scan, sometimes with other markings or brightness.
THRESHOLD = 0.94


def fingerprint(path: Path) -> np.ndarray:
    """Shrink an image to a small thumbnail with zero mean and unit length."""
    with Image.open(path) as file:
        small = file.convert("L").resize((THUMBNAIL, THUMBNAIL), Image.Resampling.BOX)
    values = np.asarray(small, dtype=np.float64).ravel()
    values -= values.mean()
    return values / max(float(np.linalg.norm(values)), 1e-12)


def group_duplicates(samples: Sequence[Sample], threshold: float = THRESHOLD) -> list[list[Sample]]:
    """Group samples whose thumbnails correlate above ``threshold``, directly or in a chain."""
    prints = np.stack([fingerprint(sample.image) for sample in samples])
    similar = prints @ prints.T >= threshold

    group_of = list(range(len(samples)))

    def find(index: int) -> int:
        while group_of[index] != index:
            index = group_of[index]
        return index

    for first, second in np.argwhere(np.triu(similar, k=1)):
        group_of[find(int(second))] = find(int(first))

    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[find(index)].append(sample)
    return list(groups.values())


def drop_duplicates(samples: Sequence[Sample], threshold: float = THRESHOLD) -> list[Sample]:
    """Keep one image from each group, and none when its copies carry different labels."""
    return [
        group[0]
        for group in group_duplicates(samples, threshold)
        if len({sample.label for sample in group}) == 1
    ]
