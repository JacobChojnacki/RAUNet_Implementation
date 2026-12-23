"""Draw ``docs/demo.gif`` from real outputs of the published networks.

    uv run python scripts/make_demo.py

No image here was used to train the classifier, not even as a copy. The last one is a mistake,
shown on purpose.
"""

from collections.abc import Iterator
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from contourpy import contour_generator
from matplotlib import font_manager
from PIL import Image, ImageColor, ImageDraw, ImageFont

from raunet.data import CLASS_NAMES, Sample, scan_busi
from raunet.evaluation.inference import Prediction, predict
from raunet.weights import load_weights

IMAGES = ("benign (350)", "malignant (155)", "normal (10)", "malignant (87)")
FRAME_MS = 60
WIDTH, HEIGHT, SIDE, MARGIN, LEFT = 960, 480, 432, 24, 492
SCALE = 2  # drawn larger and reduced, for smooth edges

BACKGROUND, INK, MUTED, TRACK = "#0d1117", "#f0f3f6", "#8b949e", "#262c36"
TEAL, ORANGE, GREEN, RED = "#22c7a6", "#ff8a4c", "#3fb950", "#ff6b6b"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """DejaVu Sans, which comes with matplotlib."""
    properties = font_manager.FontProperties(
        family="DejaVu Sans", weight="bold" if bold else "normal"
    )
    return ImageFont.truetype(font_manager.findfont(properties), size * SCALE)


TITLE, BODY, SMALL = font(19, bold=True), font(15), font(13)


def ease(value: float) -> float:
    """Slow start and slow end, from 0 to 1."""
    value = min(max(value, 0.0), 1.0)
    return value * value * (3 - 2 * value)


def contours(mask: np.ndarray) -> list[np.ndarray]:
    """Closed outlines of a mask or a probability map, in pixels of the drawn image."""
    size = SIDE * SCALE
    values = np.asarray(
        Image.fromarray(mask.astype(np.float32)).resize((size, size), Image.Resampling.BICUBIC)
    )
    padded = np.pad(values, 1)
    return [line - 1 for line in contour_generator(z=padded).lines(0.5)]


class Scene:
    """All pictures and numbers for one ultrasound image."""

    def __init__(self, sample: Sample, outline: Prediction, classes: Prediction) -> None:
        size = SIDE * SCALE
        with Image.open(sample.image) as file:
            grey = file.convert("L").resize((size, size), Image.Resampling.BICUBIC)
        self.image = grey.convert("RGB")
        attention = np.asarray(
            Image.fromarray(outline.attention).resize((size, size), Image.Resampling.BICUBIC)
        ).clip(0, 1)
        heat = (mpl.colormaps["inferno"](attention)[..., :3] * 255).astype(np.uint8)
        self.heat = Image.blend(self.image, Image.fromarray(heat), 0.72)
        self.truth = contours(outline.mask)
        self.found = contours(outline.probability)
        self.dice = outline.scores["dice"] if outline.has_tumour else None
        self.label = sample.label
        self.probability = classes.probability

    def frame(
        self, scan: float, fade: float, draw: float, truth: float, bars: float
    ) -> Image.Image:
        """Draw one moment. Every argument is the progress of one step, from 0 to 1."""
        canvas = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), BACKGROUND)
        canvas.paste(self._picture(scan, fade, draw, truth), (MARGIN * SCALE, MARGIN * SCALE))
        self._text(ImageDraw.Draw(canvas), scan, draw, truth, bars)
        return canvas.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)

    def _picture(self, scan: float, fade: float, draw: float, truth: float) -> Image.Image:
        size = SIDE * SCALE
        picture = self.image.copy()
        edge = round(ease(scan) * size)
        if edge and fade < 1:
            heat = Image.blend(self.heat, self.image, ease(fade))
            picture.paste(heat.crop((0, 0, size, edge)), (0, 0))
        pen = ImageDraw.Draw(picture)
        if 0 < scan < 1:
            pen.line([(0, edge), (size, edge)], fill=INK, width=2 * SCALE)
        for lines, progress, colour in ((self.truth, truth, TEAL), (self.found, draw, ORANGE)):
            for line in lines:
                shown = line[: round(ease(progress) * len(line))]
                if len(shown) > 1:
                    pen.line([tuple(p) for p in shown], fill=colour, width=3 * SCALE, joint="curve")
        return picture

    def _text(
        self, pen: ImageDraw.ImageDraw, scan: float, draw: float, truth: float, bars: float
    ) -> None:
        def write(x: int, y: int, text: str, style: ImageFont.FreeTypeFont, colour: str) -> None:
            pen.text((x * SCALE, y * SCALE), text, font=style, fill=colour)

        def step(y: int, number: int, title: str, active: bool) -> None:
            write(LEFT, y, str(number), TITLE, ORANGE if active else TRACK)
            write(LEFT + 30, y, title, TITLE, INK if active else TRACK)

        step(28, 1, "Look", active=scan > 0)
        if scan > 0:
            write(LEFT + 30, 56, "Bright: where the network looks", BODY, MUTED)

        step(100, 2, "Outline", active=draw > 0)
        if draw > 0:
            found = "Network" if self.found else "No tumour found"
            write(LEFT + 30, 128, found, BODY, ORANGE if self.found else MUTED)
        if truth > 0 and self.truth:
            write(LEFT + 112, 128, "Radiologists", BODY, TEAL)
            write(LEFT + 226, 128, f"overlap (Dice) {self.dice:.2f}", BODY, MUTED)

        step(172, 3, "Classify", active=bars > 0)
        answer = int(self.probability.argmax())
        for index, name in enumerate(CLASS_NAMES):
            y = 206 + 38 * index
            strong = bars > 0 and index == answer
            write(LEFT + 30, y, name, BODY, INK if strong else MUTED if bars > 0 else TRACK)
            x0, x1 = (LEFT + 130) * SCALE, (WIDTH - 90) * SCALE
            box = (y + 3) * SCALE, (y + 17) * SCALE
            pen.rounded_rectangle((x0, box[0], x1, box[1]), 4 * SCALE, fill=TRACK)
            length = (x1 - x0) * float(self.probability[index]) * ease(bars)
            if length >= 8 * SCALE:
                colour = ORANGE if strong else MUTED
                pen.rounded_rectangle((x0, box[0], x0 + length, box[1]), 4 * SCALE, fill=colour)
            if bars >= 1:
                share = f"{self.probability[index]:.0%}"
                write(WIDTH - 78, y, share, BODY, INK if strong else MUTED)

        if bars >= 1:
            correct = answer == self.label
            write(LEFT + 30, 344, f"Dataset label: {CLASS_NAMES[self.label]}", BODY, INK)
            verdict = "Correct" if correct else "Wrong: the network can be sure and mistaken"
            write(LEFT + 30, 370, verdict, TITLE if correct else BODY, GREEN if correct else RED)
        write(LEFT, 440, "Research project, not a medical device", SMALL, MUTED)

    def play(self) -> Iterator[tuple[Image.Image, int]]:
        """Yield the frames and how long each one stays, in milliseconds."""
        yield self.frame(0, 0, 0, 0, 0), 700
        for step in range(1, 15):
            yield self.frame(step / 14, 0, 0, 0, 0), FRAME_MS
        yield self.frame(1, 0, 0, 0, 0), 900
        for step in range(1, 7):
            yield self.frame(1, step / 6, 0.001, 0, 0), FRAME_MS
        if self.found:
            for step in range(1, 13):
                yield self.frame(1, 1, step / 12, 0, 0), FRAME_MS
        if self.truth:
            yield self.frame(1, 1, 1, 0, 0), 400
            for step in range(1, 9):
                yield self.frame(1, 1, 1, step / 8, 0), FRAME_MS
        yield self.frame(1, 1, 1, 1, 0), 700
        for step in range(1, 9):
            yield self.frame(1, 1, 1, 1, step / 8), FRAME_MS
        yield self.frame(1, 1, 1, 1, 1), 2400


def main() -> None:
    """Run both networks on the chosen images and save the animation."""
    root, device = Path("weights"), torch.device("cpu")
    by_name = {sample.name: sample for sample in scan_busi(Path("data/Dataset_BUSI_with_GT"))}
    samples = [by_name[name] for name in IMAGES]
    outlines = predict(load_weights(root / "segmentation.pt"), samples, device)
    classes = predict(load_weights(root / "classification.pt"), samples, device)

    frames: list[Image.Image] = []
    durations: list[int] = []
    for scene in map(Scene, samples, outlines, classes):
        for frame, duration in scene.play():
            frames.append(frame)
            durations.append(duration)

    # One palette for all frames: pure greys for the ultrasound, the colours of the text, and the
    # rest from the heat maps.
    heat = Image.new("RGB", (SIDE, SIDE * len(samples)))
    for index, scene in enumerate(map(Scene, samples, outlines, classes)):
        heat.paste(scene.heat.resize((SIDE, SIDE)), (0, SIDE * index))
    colours = [level for grey in np.linspace(0, 255, 120).round() for level in [int(grey)] * 3]
    for colour in (BACKGROUND, INK, MUTED, TRACK, TEAL, ORANGE, GREEN, RED):
        colours += ImageColor.getrgb(colour)
    colours += heat.quantize(120, method=Image.Quantize.MEDIANCUT).getpalette()[: 120 * 3]
    palette = Image.new("P", (1, 1))
    palette.putpalette(colours)
    first, *rest = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    output = Path("docs/demo.gif")
    first.save(
        output, save_all=True, append_images=rest, duration=durations, loop=0, optimize=False
    )
    print(f"{output}: {len(frames)} frames, {sum(durations) / 1000:.0f} s, "
          f"{output.stat().st_size / 1e6:.1f} MB")  # fmt: skip


if __name__ == "__main__":
    main()
