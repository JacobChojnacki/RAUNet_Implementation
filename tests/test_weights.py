"""The published PyTorch networks must behave like the TensorFlow ones they were copied from."""

from pathlib import Path

import numpy as np
import pytest
import torch

from raunet.weights import load_weights

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def keras():
    """Two synthetic images and what the original networks returned for them."""
    return np.load(ROOT / "tests" / "data" / "keras_outputs.npz")


@pytest.fixture(scope="module")
def image(keras):
    return torch.from_numpy(keras["image"].repeat(8, 1).repeat(8, 2))[:, None]


@torch.inference_mode()
def test_segmentation_matches_keras(keras, image):
    probability = load_weights(ROOT / "weights" / "segmentation.pt").network(image).sigmoid()
    np.testing.assert_allclose(probability[:, 0], keras["segmentation"], atol=1e-3)


@torch.inference_mode()
def test_classification_matches_keras(keras, image):
    probability = load_weights(ROOT / "weights" / "classification.pt").network(image).softmax(1)
    np.testing.assert_allclose(probability, keras["classification"], atol=1e-4)


def test_test_images_were_not_used_for_training():
    splits = load_weights(ROOT / "weights" / "classification.pt").splits
    assert len(splits["test"]) == 78
    assert not set(splits["train"]) & set(splits["test"])
