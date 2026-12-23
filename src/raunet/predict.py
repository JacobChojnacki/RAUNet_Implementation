"""Outline and classify one image: ``raunet-predict image.png --output result.png``."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from raunet.data.busi import CLASS_NAMES, load_image
from raunet.weights import load_weights

OUTLINE = (244, 114, 48)


@torch.inference_mode()
def segment(path: Path, weights: Path) -> np.ndarray:
    """Return the tumour mask in the original size of the image."""
    trained = load_weights(weights)
    with Image.open(path) as image:
        original_size = image.size
    probability = (
        trained.network(load_image(path, trained.image_size)[None]).sigmoid()[0, 0].numpy()
    )
    resized = Image.fromarray(probability).resize(original_size, Image.Resampling.BILINEAR)
    return np.asarray(resized) >= 0.5


@torch.inference_mode()
def classify(path: Path, weights: Path) -> dict[str, float]:
    """Return the probability of each class."""
    trained = load_weights(weights)
    probability = trained.network(load_image(path, trained.image_size)[None]).softmax(1)[0]
    return dict(zip(CLASS_NAMES, probability.tolist(), strict=True))


def draw_outline(path: Path, mask: np.ndarray, width: int = 5) -> Image.Image:
    """Draw the edge of the mask on the image."""
    grown = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(width))
    with Image.open(path) as file:
        image = file.convert("RGB")
    image.paste(OUTLINE, mask=Image.fromarray((np.asarray(grown) > 0) & ~mask))
    return image


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("prediction.png"))
    parser.add_argument("--weights", type=Path, default=Path("weights"), help="folder with weights")
    args = parser.parse_args()

    for name, probability in classify(args.image, args.weights / "classification.pt").items():
        print(f"{name:10} {probability:.1%}")
    mask = segment(args.image, args.weights / "segmentation.pt")
    draw_outline(args.image, mask).save(args.output)
    print(f"Marked {mask.mean():.1%} of the image, saved to {args.output}")


if __name__ == "__main__":
    main()
