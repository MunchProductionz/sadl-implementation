"""Run the CPU Lightning experiment from the base or named YAML config."""

import argparse
from pathlib import Path

import lightning

from sadl.config import load_config
from sadl.training import SyntheticRegression, build_training_loader


def main() -> None:
    """Train on synthetic data and print the final epoch's metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", help="Filename stem of a config in configs/experiment")
    arguments = parser.parse_args()

    config_directory = Path(__file__).resolve().parents[1] / "configs"
    config = load_config(config_directory, arguments.experiment)
    lightning.seed_everything(config.seed)
    trainer = lightning.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=config.training.max_epochs,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(SyntheticRegression(config), train_dataloaders=build_training_loader(config))
    for name, value in trainer.callback_metrics.items():
        print(f"{name}={value.item():.6g}")


if __name__ == "__main__":
    main()
