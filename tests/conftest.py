from pathlib import Path

import numpy as np
import pytest
from PIL import Image

COUNTS = {"normal": 10, "benign": 10, "malignant": 10}


def _write(path: Path, pixels: np.ndarray) -> None:
    Image.fromarray(pixels.astype(np.uint8)).save(path)


@pytest.fixture(scope="session")
def busi_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small stand-in for the dataset: noise, with a dark disc where the tumour is."""
    root = tmp_path_factory.mktemp("busi")
    generator = np.random.default_rng(0)
    rows, columns = np.mgrid[:80, :96]
    for name, count in COUNTS.items():
        (root / name).mkdir()
        for number in range(1, count + 1):
            image = generator.integers(100, 255, (10, 12)).repeat(8, 0).repeat(8, 1)
            mask = np.zeros(image.shape, dtype=bool)
            if name != "normal":
                y, x = generator.integers(25, 55, 2)
                mask = (rows - y) ** 2 + (columns - x) ** 2 < 15**2
            _write(root / name / f"{name} ({number}).png", np.where(mask, 20, image))
            _write(root / name / f"{name} ({number})_mask.png", mask * 255)
    return root
