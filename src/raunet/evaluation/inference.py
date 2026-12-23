"""Running trained networks on the dataset."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader

from raunet.data import CLASS_NAMES, BusiDataset, Sample
from raunet.evaluation.metrics import dice_per_image, iou_per_image
from raunet.models import RAUNet
from raunet.weights import Weights


@dataclass
class Prediction:
    """What the network said about one image."""

    name: str
    label: str
    image: np.ndarray
    mask: np.ndarray
    probability: np.ndarray
    scores: dict[str, float] = field(default_factory=dict)
    attention: np.ndarray | None = None

    @property
    def has_tumour(self) -> bool:
        """Whether the radiologists outlined anything."""
        return bool(self.mask.any())

    @property
    def marked(self) -> np.ndarray:
        """The pixels that the segmentation network calls a tumour."""
        return self.probability >= 0.5


@torch.inference_mode()
def predict(
    weights: Weights, samples: Sequence[Sample], device: torch.device, batch_size: int = 32
) -> list[Prediction]:
    """Run the network on the samples."""
    network = weights.network.to(device)
    predictions = []
    for batch in DataLoader(BusiDataset(samples, weights.image_size), batch_size=batch_size):
        image, mask = batch["image"].to(device), batch["mask"]
        attention = None
        if isinstance(network, RAUNet):
            logits, maps = network.forward_with_attention(image)
            probability = logits.sigmoid().cpu()
            attention = maps[-1].cpu() if maps else None
        else:
            probability = network(image).softmax(1).cpu()

        for i, name in enumerate(batch["name"]):
            prediction = Prediction(
                name=name,
                label=CLASS_NAMES[int(batch["label"][i])],
                image=batch["image"][i, 0].numpy(),
                mask=mask[i, 0].numpy() > 0,
                probability=probability[i].squeeze(0).numpy(),
                attention=None if attention is None else attention[i, 0].numpy(),
            )
            if isinstance(network, RAUNet):
                marked = probability[i : i + 1] >= 0.5
                prediction.scores = {
                    "dice": dice_per_image(marked, mask[i : i + 1]).item(),
                    "iou": iou_per_image(marked, mask[i : i + 1]).item(),
                }
            predictions.append(prediction)
    return predictions
