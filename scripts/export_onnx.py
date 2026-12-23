# /// script
# requires-python = ">=3.12"
# dependencies = ["onnx", "onnxruntime", "onnxscript", "raunet"]
#
# [tool.uv.sources]
# raunet = { path = "..", editable = true }
# ///
"""Convert the published networks to ONNX, so that the demo can run them in a browser.

uv run scripts/export_onnx.py
"""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from torch import Tensor, nn

from raunet.models import RAUNet
from raunet.weights import load_weights


class Segmentation(nn.Module):
    """Returns the probability of a tumour and the finest attention map for each pixel."""

    def __init__(self, network: RAUNet) -> None:
        super().__init__()
        self.network = network

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor]:
        """Run the network."""
        logits, attention = self.network.forward_with_attention(image)
        return logits.sigmoid(), attention[-1]


class Classification(nn.Module):
    """Returns the probability of each class."""

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, image: Tensor) -> Tensor:
        """Run the network."""
        return self.network(image).softmax(1)


def remove_notes(path: Path) -> None:
    """Remove the exporter's debugging notes, which contain file paths of this computer."""
    model = onnx.load(path)
    graph = model.graph
    tensors = (*graph.initializer, *graph.value_info, *graph.input, *graph.output)
    for part in (model, graph, *graph.node, *tensors):
        part.ClearField("doc_string")
        part.ClearField("metadata_props")
    onnx.save(model, path)


def export(network: nn.Module, names: list[str], path: Path) -> None:
    """Save the network and check that ONNX Runtime returns the same numbers."""
    image = torch.rand(1, 1, 128, 128)
    torch.onnx.export(
        network.eval(),
        (image,),
        path,
        input_names=["image"],
        output_names=names,
        dynamo=True,
        external_data=False,
    )
    remove_notes(path)
    with torch.inference_mode():
        expected = network(image)
    expected = expected if isinstance(expected, tuple) else (expected,)
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    for ours, theirs in zip(expected, session.run(None, {"image": image.numpy()}), strict=True):
        np.testing.assert_allclose(ours.numpy(), theirs, atol=1e-3)
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    """Export both networks."""
    root = Path(__file__).parents[1]
    output = root / "demo" / "models"
    output.mkdir(exist_ok=True)
    segmentation = load_weights(root / "weights" / "segmentation.pt").network
    classification = load_weights(root / "weights" / "classification.pt").network
    export(Segmentation(segmentation), ["probability", "attention"], output / "segmentation.onnx")
    export(Classification(classification), ["probability"], output / "classification.onnx")


if __name__ == "__main__":
    main()
