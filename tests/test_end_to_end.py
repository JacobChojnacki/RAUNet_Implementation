"""Train for one epoch from the real config files, build the report and use the weights."""

import json
import shutil
import sys

import pytest

from raunet import cli, predict
from raunet.evaluation import report

FILES = {
    "segmentation": ["dice.png", "examples.png", "learning_curves.png"],
    "classification": ["summary.png", "learning_curves.png"],
}
MODEL_OPTIONS = {
    "segmentation": [],
    "classification": ["--model.init_args.model.init_args.image_size", 32],
}


def _run(monkeypatch, module, *arguments):
    monkeypatch.setattr(sys, "argv", ["raunet", *map(str, arguments)])
    module.main()


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    return tmp_path_factory.mktemp("weights")


@pytest.mark.parametrize("task", ["segmentation", "classification"])
def test_fit_and_report(task, busi_root, tmp_path, weights, monkeypatch, request):
    config = request.config.rootpath / "configs" / f"{task}.yaml"
    monkeypatch.chdir(tmp_path)
    _run(
        monkeypatch, cli, "fit", "--config", config,
        "--data.data_dir", busi_root, "--data.image_size", 32, "--data.batch_size", 8,
        "--trainer.max_epochs", 1, "--trainer.accelerator", "cpu",
        "--trainer.enable_progress_bar", "false",
        *MODEL_OPTIONS[task],
    )  # fmt: skip
    run = tmp_path / "runs" / task / "version_0"
    output = tmp_path / "report"
    shutil.copy(run / "weights.pt", weights / f"{task}.pt")
    _run(
        monkeypatch, report, run / "weights.pt", "--history", run / "metrics.csv",
        "--data-dir", busi_root, "--output", output,
    )  # fmt: skip

    assert all((output / name).stat().st_size > 0 for name in FILES[task])
    assert json.loads((output / "metrics.json").read_text())["images"] == 6
    assert json.loads((output / "metrics.json").read_text())["held_out"]
    assert len((output / "predictions.csv").read_text().splitlines()) == 7


def test_predict(busi_root, tmp_path, weights, monkeypatch, capsys):
    output = tmp_path / "result.png"
    image = busi_root / "benign" / "benign (1).png"
    _run(monkeypatch, predict, image, "--weights", weights, "--output", output)
    assert output.exists()
    assert "malignant" in capsys.readouterr().out
