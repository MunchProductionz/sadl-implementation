"""Run matched CPU experiments and save raw per-step metrics as JSON."""

import argparse
from pathlib import Path

import lightning
from torch import Tensor

from sadl.config import ExperimentConfig, load_config
from sadl.training import SyntheticRegression, build_training_loader
from sadl.visualization.results import ComparisonResults, ComparisonRun, StepMetrics


def record_run(name: str, label: str, config: ExperimentConfig) -> ComparisonRun:
    """Train one method from the shared seed and collect its batch metrics."""
    steps: list[StepMetrics] = []

    def record_step(metrics: dict[str, Tensor]) -> None:
        """Save detached values before Lightning aggregates metrics by epoch."""
        values = {}
        for metric_name, value in metrics.items():
            values[metric_name] = value.item()
        steps.append(StepMetrics.model_validate(values))

    lightning.seed_everything(config.seed)
    trainer = lightning.Trainer(
        accelerator="cpu",
        devices=1,
        deterministic=True,
        max_epochs=config.training.max_epochs,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(
        SyntheticRegression(config, record_step=record_step),
        train_dataloaders=build_training_loader(config),
    )
    return ComparisonRun(name=name, label=label, supply_weight=config.sadl.supply_weight, steps=steps)


def main() -> None:
    """Run the base config and its comparison overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/comparison"),
        help="Experiment directory that will contain results/",
    )
    arguments = parser.parse_args()

    config_directory = Path(__file__).resolve().parents[1] / "configs"
    base = load_config(config_directory)
    runs = [record_run("sadl", "SADL", base)]
    for name, label in (
        ("endpoint_covariance", "Endpoint covariance"),
        ("encoder_variance_covariance", "Encoder Var/Cov"),
        ("task_only", "Task only"),
    ):
        runs.append(record_run(name, label, load_config(config_directory, name)))

    results = ComparisonResults(
        seed=base.seed,
        epochs=base.training.max_epochs,
        samples=base.data.num_samples,
        batch_size=base.data.batch_size,
        runs=runs,
    )
    results_path = arguments.output_dir / "results" / "results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(results.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(results_path)


if __name__ == "__main__":
    main()
