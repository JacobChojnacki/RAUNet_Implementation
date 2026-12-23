import shutil

import numpy as np
import pytest
import torch
from PIL import Image

from raunet.data import BusiDataModule, BusiDataset, scan_busi
from raunet.data.busi import load_mask
from raunet.data.duplicates import drop_duplicates, group_duplicates
from raunet.evaluation.report import seen_copies


@pytest.fixture
def root_with_copies(busi_root, tmp_path):
    root = tmp_path / "busi"
    shutil.copytree(busi_root, root)
    # The same image twice in one class, and one image in two classes.
    shutil.copy(root / "benign" / "benign (1).png", root / "benign" / "benign (11).png")
    shutil.copy(root / "benign" / "benign (2).png", root / "malignant" / "malignant (11).png")
    return root


def test_scan_finds_images_and_not_masks(busi_root):
    samples = scan_busi(busi_root)
    assert len(samples) == 30
    assert all("_mask" not in sample.name and len(sample.masks) == 1 for sample in samples)


def test_scan_explains_a_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError, match="Download the dataset"):
        scan_busi(tmp_path)


def test_several_masks_are_joined(tmp_path):
    paths = []
    for index in range(2):
        pixels = np.zeros((64, 64), dtype=np.uint8)
        pixels[:, index * 32 : (index + 1) * 32] = 255
        paths.append(tmp_path / f"{index}.png")
        Image.fromarray(pixels).save(paths[-1])
    assert load_mask(paths, 64).all()


def test_item_has_expected_shapes_and_values(busi_root):
    item = BusiDataset(scan_busi(busi_root), size=32)[29]
    assert item["image"].shape == item["mask"].shape == (1, 32, 32)
    assert 0 <= item["image"].min() <= item["image"].max() <= 1
    assert set(item["mask"].unique().tolist()) == {0.0, 1.0}


def test_copies_are_grouped_and_conflicting_labels_dropped(root_with_copies):
    samples = scan_busi(root_with_copies)
    assert sorted(len(group) for group in group_duplicates(samples))[-2:] == [2, 2]
    names = {sample.name for sample in drop_duplicates(samples)}
    assert len(names) == 29
    assert "benign (2)" not in names
    assert "malignant (11)" not in names


def test_copies_of_training_images_are_found(root_with_copies):
    splits = {"train": ["benign (1)", "benign (3)"], "test": ["benign (11)", "benign (4)"]}
    assert seen_copies(splits, scan_busi(root_with_copies)) == {"benign (11)"}


def test_folds_cover_every_image_once_without_overlap(busi_root):
    tested = []
    for fold in range(5):
        parts = BusiDataModule(str(busi_root), fold=fold).split()
        names = {part: {s.name for s in samples} for part, samples in parts.items()}
        assert not names["train"] & names["val"]
        assert not names["train"] & names["test"]
        assert not names["val"] & names["test"]
        tested += names["test"]
    assert sorted(tested) == sorted(s.name for s in scan_busi(busi_root))


def test_copies_never_end_up_in_two_parts(root_with_copies):
    groups = group_duplicates(scan_busi(root_with_copies))
    for fold in range(5):
        parts = BusiDataModule(str(root_with_copies), fold=fold).split().values()
        for group in groups:
            names = {sample.name for sample in group}
            assert sum(any(s.name in names for s in samples) for samples in parts) <= 1


def test_split_is_repeatable(busi_root):
    assert BusiDataModule(str(busi_root)).split() == BusiDataModule(str(busi_root)).split()


def test_augmentation_moves_image_and_mask_together(busi_root):
    data = BusiDataModule(str(busi_root), image_size=64)
    data.setup("fit")
    torch.manual_seed(0)
    for item in data.train_set:
        if item["mask"].sum() > 100:
            inside = item["image"][item["mask"] > 0].mean()
            assert inside < item["image"][item["mask"] == 0].mean()
