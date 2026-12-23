"""What both tasks have in common."""

from typing import Any

import lightning as L
import torch
from torch import Tensor, nn


class Task(L.LightningModule):
    """A network trained with AdamW and a cosine learning rate schedule."""

    def __init__(self, model: nn.Module, learning_rate: float, weight_decay: float) -> None:
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

    def forward(self, x: Tensor) -> Tensor:
        """Return the logits of the network."""
        return self.model(x)

    def configure_optimizers(self) -> Any:
        """Lower the learning rate to almost zero by the last epoch."""
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        epochs = self.trainer.max_epochs or 1
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
