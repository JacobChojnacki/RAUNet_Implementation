"""Score trained networks and draw the figures.

One weights file is tested on the images it has not seen. Test images with a copy among the
training images do not count, because the network has seen them. Files from several folds of a
cross-validation are tested on their own fold each and pooled. If a file does not say which
images were used for training, all images are used and the report says ``"held_out": false``.
"""

import argparse
import csv
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    roc_auc_score,
)

from raunet.data import CLASS_NAMES, Sample, scan_busi
from raunet.data.duplicates import group_duplicates
from raunet.evaluation import figures
from raunet.evaluation.inference import Prediction, predict
from raunet.evaluation.metrics import bootstrap_interval
from raunet.models import RAUNet
from raunet.weights import Weights, load_weights

Score = dict[str, Any]


def _score(statistic: Callable[[np.ndarray], float], size: int) -> Score:
    low, high = bootstrap_interval(statistic, size)
    value = statistic(np.arange(size))
    return {"value": round(value, 4), "ci95": [round(low, 4), round(high, 4)]}


def segmentation_scores(predictions: Sequence[Prediction]) -> dict[str, Score]:
    """Mean Dice and IoU on images with a tumour, and false alarms on the others."""

    def mean(values: list[float]) -> Score:
        array = np.array(values)
        return _score(lambda index: float(array[index].mean()), len(array))

    scores = {}
    groups = {"all": CLASS_NAMES, "benign": ("benign",), "malignant": ("malignant",)}
    for metric in ("dice", "iou"):
        for group, labels in groups.items():
            scores[f"{metric}_{group}"] = mean(
                [p.scores[metric] for p in predictions if p.label in labels and p.has_tumour]
            )
    empty = [float(p.marked.any()) for p in predictions if not p.has_tumour]
    if empty:
        scores["false_alarms"] = mean(empty)
    return scores


def classification_scores(truth: np.ndarray, probability: np.ndarray) -> dict[str, Score]:
    """Accuracy, agreement beyond chance and ranking quality."""
    predicted, size = probability.argmax(1), len(truth)

    def unless_class_missing(
        statistic: Callable[[np.ndarray], float],
    ) -> Callable[[np.ndarray], float]:
        def checked(index: np.ndarray) -> float:
            complete = len(np.unique(truth[index])) == len(CLASS_NAMES)
            return float(statistic(index)) if complete else float("nan")

        return checked

    statistics: dict[str, Callable[[np.ndarray], float]] = {
        "accuracy": lambda i: float(accuracy_score(truth[i], predicted[i])),
        "balanced_accuracy": unless_class_missing(
            lambda i: balanced_accuracy_score(truth[i], predicted[i])
        ),
        "kappa": lambda i: float(cohen_kappa_score(truth[i], predicted[i])),
        "auroc": unless_class_missing(
            lambda i: roc_auc_score(truth[i], probability[i], multi_class="ovr")
        ),
    }
    return {name: _score(statistic, size) for name, statistic in statistics.items()}


def _labels(predictions: Sequence[Prediction]) -> tuple[np.ndarray, np.ndarray]:
    truth = np.array([CLASS_NAMES.index(p.label) for p in predictions])
    return truth, np.stack([p.probability for p in predictions])


def seen_copies(splits: dict[str, list[str]], samples: Sequence[Sample]) -> set[str]:
    """Names of test images that have a copy among the training images."""
    train, test = set(splits["train"]), set(splits["test"])
    groups = [{sample.name for sample in group} for group in group_duplicates(samples)]
    return {name for group in groups if group & train for name in group & test}


def write_predictions(predictions: Sequence[Prediction], path: Path) -> None:
    """One row per image."""
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        if predictions[0].scores:
            writer.writerow(["image", "label", "dice", "iou", "marked_share"])
            for p in predictions:
                scores = [f"{p.scores[name]:.4f}" for name in ("dice", "iou")]
                writer.writerow([p.name, p.label, *scores, f"{p.marked.mean():.4f}"])
        else:
            writer.writerow(["image", "label", *(f"p_{name}" for name in CLASS_NAMES)])
            for p in predictions:
                writer.writerow([p.name, p.label, *(f"{value:.4f}" for value in p.probability)])


def build_report(
    networks: Sequence[Weights], samples: Sequence[Sample], output: Path, device: torch.device
) -> dict[str, Any]:
    """Test the networks and write the scores, the predictions and the figures."""
    output.mkdir(parents=True, exist_ok=True)
    by_name = {sample.name: sample for sample in samples}
    held_out = all(weights.splits for weights in networks)
    if len(networks) > 1 and not held_out:
        raise ValueError("only networks with known test images can be pooled")

    predictions: list[Prediction] = []
    copies: set[str] = set()
    for weights in networks:
        names = weights.splits["test"] if weights.splits else list(by_name)
        predictions += predict(weights, [by_name[name] for name in names], device)
        if weights.splits:
            copies |= seen_copies(weights.splits, samples)
    if len({p.name for p in predictions}) < len(predictions):
        raise ValueError("the test sets overlap: use one weights file per fold")
    everything = predictions
    predictions = [p for p in everything if p.name not in copies]
    write_predictions(predictions, output / "predictions.csv")

    report: dict[str, Any] = {"images": len(predictions), "held_out": held_out}
    if isinstance(networks[0].network, RAUNet):
        report["scores"] = segmentation_scores(predictions)
        figures.dice_distribution(predictions, output / "dice.png")
        figures.segmentation_examples(predictions, output / "examples.png")
    else:
        truth, probability = _labels(predictions)
        report["scores"] = classification_scores(truth, probability)
        if copies:
            report["with_copies"] = {
                "images": len(everything),
                "scores": classification_scores(*_labels(everything)),
            }
        figures.classification_summary(truth, probability, output / "summary.png")

    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("weights", nargs="+", type=Path, help="one file, or one for each fold")
    parser.add_argument("--output", type=Path, required=True, help="folder for the report")
    parser.add_argument("--history", nargs="*", type=Path, help="metrics.csv of each training")
    parser.add_argument("--data-dir", type=Path, default=Path("data/Dataset_BUSI_with_GT"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    networks = [load_weights(path) for path in args.weights]
    report = build_report(
        networks, scan_busi(args.data_dir), args.output, torch.device(args.device)
    )
    if args.history:
        figures.learning_curves(args.history, args.output / "learning_curves.png")

    print(f"{report['images']} images, held out: {report['held_out']}")
    for name, score in report["scores"].items():
        low, high = score["ci95"]
        print(f"{name:20} {score['value']:.3f}  (95% CI {low:.3f} to {high:.3f})")


if __name__ == "__main__":
    main()
