"""Telling normal, benign and malignant images apart."""

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor, nn
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassAUROC, MulticlassCohenKappa

from raunet.data.busi import CLASS_NAMES, Item
from raunet.tasks.base import Task

Stage = Literal["train", "val", "test"]


class ClassificationTask(Task):
    """Trains a network that returns one logit per class.

    Args:
        model: The network.
        learning_rate: Learning rate at the start.
        weight_decay: Weight decay of AdamW.
        class_weights: Weight of each class in the loss, in the order normal, benign, malignant.
    """

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        class_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__(model, learning_rate, weight_decay)
        self.loss = nn.CrossEntropyLoss(torch.tensor(class_weights) if class_weights else None)
        classes = len(CLASS_NAMES)
        metrics = MetricCollection(
            {
                "accuracy": MulticlassAccuracy(classes, average="micro"),
                "balanced_accuracy": MulticlassAccuracy(classes, average="macro"),
                "kappa": MulticlassCohenKappa(classes),
                "auroc": MulticlassAUROC(classes),
            }
        )
        self.val_metrics = metrics.clone(prefix="val/")
        self.test_metrics = metrics.clone(prefix="test/")

    def _loss(self, batch: Item, stage: Stage) -> tuple[Tensor, Tensor]:
        logits, label = self(batch["image"]), batch["label"]
        loss = self.loss(logits, label)
        self.log(f"{stage}/loss", loss, on_step=False, on_epoch=True, batch_size=len(logits))
        return loss, logits

    def training_step(self, batch: Item, batch_idx: int) -> Tensor:
        """Loss of one training batch."""
        return self._loss(batch, "train")[0]

    def validation_step(self, batch: Item, batch_idx: int) -> None:
        """Loss and scores of one validation batch."""
        _, logits = self._loss(batch, "val")
        self.val_metrics.update(logits, batch["label"])
        self.log_dict(self.val_metrics, on_epoch=True)

    def test_step(self, batch: Item, batch_idx: int) -> None:
        """Loss and scores of one test batch."""
        _, logits = self._loss(batch, "test")
        self.test_metrics.update(logits, batch["label"])
        self.log_dict(self.test_metrics, on_epoch=True)
