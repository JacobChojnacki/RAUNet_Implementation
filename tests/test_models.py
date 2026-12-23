import pytest
import torch

from raunet.losses import DiceBCELoss, JaccardLoss
from raunet.models import DualPathClassifier, RAUNet

SMALL = (4, 8, 8, 16)


@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("attention", [True, False])
def test_raunet_keeps_resolution(residual, attention):
    network = RAUNet(channels=SMALL, dilations=(1, 1, 2, 3), residual=residual, attention=attention)
    logits, weights = network.forward_with_attention(torch.rand(2, 1, 32, 48))
    assert logits.shape == (2, 1, 32, 48)
    assert len(weights) == (3 if attention else 0)
    assert all(w.min() >= 0 and w.max() <= 1 for w in weights)


def test_raunet_rejects_sizes_it_cannot_halve():
    with pytest.raises(ValueError, match="divisible by 8"):
        RAUNet(channels=SMALL, dilations=(1, 1, 2, 3))(torch.rand(1, 1, 30, 32))


def test_every_parameter_is_trained():
    network = RAUNet(channels=SMALL, dilations=(1, 1, 2, 3))
    network(torch.rand(2, 1, 32, 32)).sum().backward()
    assert all(p.grad is not None for p in network.parameters())


def test_classifier_returns_one_logit_per_class():
    assert DualPathClassifier(image_size=32, channels=SMALL)(torch.rand(2, 1, 32, 32)).shape == (
        2,
        3,
    )


@pytest.mark.parametrize("loss", [DiceBCELoss(), JaccardLoss()])
def test_losses_reward_the_right_answer(loss):
    mask = torch.zeros(2, 1, 16, 16)
    mask[:, :, 4:10, 4:10] = 1
    right = (mask * 2 - 1) * 20
    assert loss(right, mask) < 0.01
    assert loss(-right, mask) > 0.9
