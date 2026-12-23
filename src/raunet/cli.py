"""Command line for training: ``raunet fit --config configs/segmentation.yaml``."""

from pathlib import Path

import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.cli import LightningCLI

from raunet.data import BusiDataModule
from raunet.tasks.base import Task
from raunet.weights import save_weights


class TrainingCLI(LightningCLI):
    """Builds the task, the data and the trainer from a config file."""

    def after_fit(self) -> None:
        """Save the best network next to its checkpoint, with the image names of each split."""
        checkpoint = self.trainer.checkpoint_callback
        if not isinstance(checkpoint, ModelCheckpoint) or not checkpoint.best_model_path:
            return
        best = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(best["state_dict"])
        save_weights(
            self.model.model,
            Path(self.trainer.log_dir or ".") / "weights.pt",
            image_size=self.datamodule.hparams["image_size"],
            splits={
                part: [sample.name for sample in samples]
                for part, samples in self.datamodule.split().items()
            },
            options=self.config["fit"]["model"]["init_args"]["model"]["init_args"].as_dict(),
        )


def main() -> None:
    """Command line entry point."""
    TrainingCLI(
        Task,
        BusiDataModule,
        subclass_mode_model=True,
        seed_everything_default=42,
        save_config_kwargs={"overwrite": True},
    )


if __name__ == "__main__":
    main()
