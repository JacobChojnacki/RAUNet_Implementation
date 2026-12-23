"""Outlining the tumour."""

from typing import Literal, cast

from torch import Tensor, nn
from torchmetrics import MeanMetric

from raunet.data.busi import Item
from raunet.evaluation.metrics import dice_per_image, iou_per_image
from raunet.tasks.base import Task

Stage = Literal["train", "val", "test"]


class SegmentationTask(Task):
    """Trains a network that returns one logit per pixel.

    Dice and IoU are averaged over images with a tumour. Images without one are counted
    separately, as the share in which the network wrongly marks something.

    Args:
        model: The network.
        loss: Compares logits with the mask.
        learning_rate: Learning rate at the start.
        weight_decay: Weight decay of AdamW.
        threshold: Probability from which a pixel counts as tumour.
    """

    def __init__(
        self,
        model: nn.Module,
        loss: nn.Module,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        threshold: float = 0.5,
    ) -> None:
        super().__init__(model, learning_rate, weight_decay)
        self.loss = loss
        self.threshold = threshold
        self.metrics = nn.ModuleDict(
            {
                f"{stage}_{name}": MeanMetric()
                for stage in ("val", "test")
                for name in ("dice", "iou", "false_alarms")
            }
        )

    def _step(self, batch: Item, stage: Stage) -> Tensor:
        logits, mask = self(batch["image"]), batch["mask"]
        loss = self.loss(logits, mask)
        self.log(f"{stage}/loss", loss, on_step=False, on_epoch=True, batch_size=len(mask))
        if stage != "train":
            self._measure(logits.sigmoid() >= self.threshold, mask.bool(), stage)
        return loss

    def _measure(self, prediction: Tensor, mask: Tensor, stage: Stage) -> None:
        tumour = mask.flatten(1).any(dim=1)
        values = {
            "dice": dice_per_image(prediction, mask)[tumour],
            "iou": iou_per_image(prediction, mask)[tumour],
            "false_alarms": prediction.flatten(1).any(dim=1)[~tumour].float(),
        }
        for name, value in values.items():
            metric = cast(MeanMetric, self.metrics[f"{stage}_{name}"])
            if len(value):
                metric.update(value)
            self.log(f"{stage}/{name}", metric, on_epoch=True, prog_bar=name == "dice")

    def training_step(self, batch: Item, batch_idx: int) -> Tensor:
        """Loss of one training batch."""
        return self._step(batch, "train")

    def validation_step(self, batch: Item, batch_idx: int) -> None:
        """Loss and scores of one validation batch."""
        self._step(batch, "val")

    def test_step(self, batch: Item, batch_idx: int) -> None:
        """Loss and scores of one test batch."""
        self._step(batch, "test")
