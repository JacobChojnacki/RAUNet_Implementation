"""Cross-validation splits and data loaders."""

from pathlib import Path
from typing import Literal

import lightning as L
import torch
from sklearn.model_selection import StratifiedKFold
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import tv_tensors
from torchvision.transforms import v2

from raunet.data.busi import BusiDataset, Item, Sample, scan_busi
from raunet.data.duplicates import drop_duplicates


class Augment:
    """Random flips, small shifts and brightness changes, the same geometry for image and mask."""

    def __init__(self) -> None:
        self.geometry = v2.Compose(
            [
                v2.RandomHorizontalFlip(),
                v2.RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.85, 1.2)),
            ]
        )
        self.intensity = v2.ColorJitter(brightness=0.2, contrast=0.2)

    def __call__(self, image: tv_tensors.Image, mask: tv_tensors.Mask) -> tuple[Tensor, Tensor]:
        """Transform one image and its mask."""
        image, mask = self.geometry(image, mask)
        return self.intensity(image), mask


class BusiDataModule(L.LightningDataModule):
    """One fold of a stratified cross-validation on images without duplicates.

    Fold ``fold`` is the test set, the next one is for validation, the rest is for training.
    The split depends only on the files and ``seed``.
    """

    def __init__(
        self,
        data_dir: str = "data/Dataset_BUSI_with_GT",
        image_size: int = 128,
        batch_size: int = 16,
        fold: int = 0,
        num_folds: int = 5,
        seed: int = 42,
        num_workers: int = 0,
    ) -> None:
        super().__init__()
        if not 0 <= fold < num_folds:
            raise ValueError(f"fold must be between 0 and {num_folds - 1}, got {fold}")
        self.save_hyperparameters()

    def split(self) -> dict[Literal["train", "val", "test"], list[Sample]]:
        """Return the samples of each part."""
        samples = drop_duplicates(scan_busi(Path(self.hparams["data_dir"])))
        num_folds, fold = self.hparams["num_folds"], self.hparams["fold"]
        folds = StratifiedKFold(num_folds, shuffle=True, random_state=self.hparams["seed"])
        parts = [
            [samples[i] for i in indices]
            for _, indices in folds.split(samples, [sample.label for sample in samples])
        ]
        val_fold = (fold + 1) % num_folds
        train = [s for i, part in enumerate(parts) if i not in (fold, val_fold) for s in part]
        return {"train": train, "val": parts[val_fold], "test": parts[fold]}

    def setup(self, stage: str | None = None) -> None:
        """Build the three datasets."""
        parts = self.split()
        size = self.hparams["image_size"]
        self.train_set = BusiDataset(parts["train"], size, Augment())
        self.val_set = BusiDataset(parts["val"], size)
        self.test_set = BusiDataset(parts["test"], size)

    def _loader(self, dataset: BusiDataset, train: bool = False) -> DataLoader[Item]:
        workers = self.hparams["num_workers"]
        return DataLoader(
            dataset,
            batch_size=self.hparams["batch_size"],
            shuffle=train,
            drop_last=train,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def train_dataloader(self) -> DataLoader[Item]:
        """Shuffled and augmented images."""
        return self._loader(self.train_set, train=True)

    def val_dataloader(self) -> DataLoader[Item]:
        """Images for choosing the best epoch."""
        return self._loader(self.val_set)

    def test_dataloader(self) -> DataLoader[Item]:
        """Images used only once, for the final score."""
        return self._loader(self.test_set)
