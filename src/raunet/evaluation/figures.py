"""Figures for the report."""

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from raunet.data import CLASS_NAMES
from raunet.evaluation.inference import Prediction

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
CLASS_COLOURS = dict(zip(CLASS_NAMES, (AQUA, BLUE, ORANGE), strict=True))
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])

STYLE: Any = {
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "figure.dpi": 200,
    "savefig.facecolor": "white",
}


def save(figure: Figure, path: Path) -> None:
    """Write the figure and free its memory."""
    figure.savefig(path, bbox_inches="tight", pad_inches=0.15, metadata={"Software": ""})
    plt.close(figure)


def _read_log(path: Path, column: str) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as file:
        rows = [(int(r["epoch"]), float(r[column])) for r in csv.DictReader(file) if r.get(column)]
    epochs, values = zip(*rows, strict=True)
    return np.array(epochs) + 1, np.array(values)


def learning_curves(logs: Sequence[Path], path: Path) -> None:
    """Loss and validation score during training: one thin line per run and their mean."""
    with logs[0].open() as file:
        columns = next(csv.reader(file))
    metric = next(name for name in ("val/iou", "val/dice", "val/auroc") if name in columns)
    metric_name = {"val/iou": "IoU", "val/dice": "Dice", "val/auroc": "AUROC"}[metric]

    with plt.rc_context(STYLE):
        figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
        series = [
            (left, "train/loss", "training", BLUE),
            (left, "val/loss", "validation", ORANGE),
            (right, metric.replace("val", "train"), "training", BLUE),
            (right, metric, "validation", ORANGE),
        ]
        for axes, column, name, colour in series:
            if column not in columns:
                continue
            curves = [_read_log(log, column) for log in logs]
            if len(curves) > 1:
                for epochs, values in curves:
                    axes.plot(epochs, values, color=colour, linewidth=0.7, alpha=0.3)
            shortest = min(len(values) for _, values in curves)
            mean = np.mean([values[:shortest] for _, values in curves], axis=0)
            axes.plot(curves[0][0][:shortest], mean, color=colour, linewidth=2, label=name)
            if axes is right and name == "validation":
                best = int(mean.argmax())
                axes.plot(best + 1, mean[best], "o", color=colour, markersize=7, zorder=3)
                axes.annotate(
                    f"best {mean[best]:.3f}, epoch {best + 1}",
                    (best + 1, mean[best]),
                    xytext=(0, -48),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    arrowprops={"arrowstyle": "-", "color": MUTED},
                )
        left.set(title="Loss", xlabel="Epoch", ylim=(0, None))
        right.set(title=metric_name, xlabel="Epoch", ylim=(0, 1))
        left.legend()
        right.legend(loc="lower right")
        save(figure, path)


def dice_distribution(predictions: Sequence[Prediction], path: Path) -> None:
    """Dice of every test image with a tumour, one dot each, by class."""
    generator = np.random.default_rng(0)
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(figsize=(9, 2.6), layout="constrained")
        names = ("benign", "malignant")
        for row, name in enumerate(names):
            dice = np.array(
                [p.scores["dice"] for p in predictions if p.label == name and p.has_tumour]
            )
            height = row + generator.uniform(-0.25, 0.25, len(dice))
            axes.scatter(dice, height, s=14, color=CLASS_COLOURS[name], alpha=0.5, linewidths=0)
            median = float(np.median(dice))
            axes.plot([median, median], [row - 0.33, row + 0.33], color=INK, linewidth=2)
            axes.text(median, row + 0.37, f"median {median:.2f}", ha="center", va="bottom")
        axes.set_yticks(range(len(names)), names, color=INK)
        axes.set(xlim=(-0.02, 1.02), ylim=(-0.5, len(names) - 0.3))
        axes.set_xlabel("Dice: overlap with the radiologists' outline, 1 is perfect")
        axes.grid(axis="y", visible=False)
        save(figure, path)


def pick_examples(
    predictions: Sequence[Prediction], percentiles: Sequence[int] = (90, 50, 10)
) -> list[tuple[int, Prediction]]:
    """Choose images by the rank of their Dice within the class, so none are hand-picked."""
    chosen = []
    for name in ("benign", "malignant"):
        ranked = sorted(
            (p for p in predictions if p.label == name and p.has_tumour),
            key=lambda p: (p.scores["dice"], p.name),
        )
        chosen += [(q, ranked[round(q / 100 * (len(ranked) - 1))]) for q in percentiles]
    return chosen


def _outline(axes: Axes, mask: np.ndarray, colour: str) -> None:
    if mask.any():
        axes.contour(mask.astype(float), levels=[0.5], colors=[colour], linewidths=1.6)


def segmentation_examples(predictions: Sequence[Prediction], path: Path) -> None:
    """Good, typical and poor results: the image, both outlines and the attention weights."""
    examples = pick_examples(predictions)
    rows = ["Ultrasound", "Outlines"]
    if examples[0][1].attention is not None:
        rows.append("Attention")
    ranks = {90: "good", 50: "typical", 10: "poor"}
    with plt.rc_context(STYLE):
        figure, grid = plt.subplots(
            len(rows), len(examples), figsize=(11, 1.95 * len(rows) + 0.6), layout="constrained"
        )
        for column, (percentile, example) in enumerate(examples):
            for axes in grid[:, column]:
                axes.imshow(example.image, cmap="gray", vmin=0, vmax=1)
                axes.set(xticks=[], yticks=[])
                axes.spines[:].set_visible(False)
                axes.grid(visible=False)
            _outline(grid[1, column], example.mask, AQUA)
            _outline(grid[1, column], example.marked, ORANGE)
            if example.attention is not None:
                grid[2, column].imshow(example.attention, cmap="inferno", vmin=0, vmax=1)
            grid[0, column].set_title(
                f"{example.label}, {ranks[percentile]}\nDice {example.scores['dice']:.2f}",
                fontsize=10,
            )
        for row, title in enumerate(rows):
            grid[row, 0].set_ylabel(title, color=INK)
        figure.legend(
            handles=[
                Line2D([], [], color=AQUA, linewidth=2, label="radiologists"),
                Line2D([], [], color=ORANGE, linewidth=2, label="network"),
            ],
            loc="outside lower center",
            ncols=2,
        )
        save(figure, path)


def classification_summary(truth: np.ndarray, probability: np.ndarray, path: Path) -> None:
    """Confusion matrix and one ROC curve per class."""
    counts = confusion_matrix(truth, probability.argmax(1), labels=range(len(CLASS_NAMES)))
    share = counts / counts.sum(1, keepdims=True)
    with plt.rc_context(STYLE):
        figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
        left.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for (row, column), value in np.ndenumerate(counts):
            left.text(
                column,
                row,
                f"{value}\n{share[row, column]:.0%}",
                ha="center",
                va="center",
                color="white" if share[row, column] > 0.45 else INK,
            )
        left.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
        left.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
        left.set(title="Confusion matrix", xlabel="Network", ylabel="Dataset label")
        left.spines[:].set_visible(False)
        left.grid(visible=False)

        right.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":")
        for index, name in enumerate(CLASS_NAMES):
            positive = truth == index
            false_rate, true_rate, _ = roc_curve(positive, probability[:, index])
            area = roc_auc_score(positive, probability[:, index])
            label = f"{name}, AUC {area:.2f}"
            right.plot(false_rate, true_rate, color=CLASS_COLOURS[name], linewidth=2, label=label)
        right.set(
            title="ROC, each class against the rest",
            xlabel="False positive rate",
            ylabel="True positive rate",
            aspect="equal",
        )
        right.legend(loc="lower right")
        save(figure, path)
