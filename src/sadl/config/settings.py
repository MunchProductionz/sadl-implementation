"""Load YAML experiment settings and validate the merged configuration."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ProjectConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class DataConfig(ProjectConfigModel):
    num_samples: int = Field(ge=2)
    batch_size: int = Field(ge=2)

    @model_validator(mode="after")
    def validate_batch_size(self) -> "DataConfig":
        """Require enough samples for a complete training batch."""
        if self.num_samples < self.batch_size:
            raise ValueError("num_samples must be at least batch_size")
        return self


class ModelConfig(ProjectConfigModel):
    input_width: int = Field(ge=2)
    encoder_width: int = Field(gt=0)
    projector_width: int = Field(gt=0)
    encoder_initial_weight_scale: float = Field(gt=0)
    encoder_initial_bias: float = Field(gt=0)


class TrainingConfig(ProjectConfigModel):
    max_epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    encoder_variance_covariance_weight: float = Field(ge=0)


class SadlConfig(ProjectConfigModel):
    demand_weight: float = Field(ge=0)
    supply_weight: float = Field(ge=0)
    capacity_scale: float = Field(gt=0)
    ridge_coefficient: float = Field(gt=0, lt=1)
    epsilon: float = Field(gt=0)


class ExperimentConfig(ProjectConfigModel):
    seed: int = Field(ge=0, le=2**32 - 1)
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    sadl: SadlConfig


def read_yaml_mapping(config_path: Path) -> dict[str, object]:
    """Read a YAML configuration containing a mapping at its root."""
    with config_path.open(encoding="utf-8") as config_file:
        values = yaml.safe_load(config_file)
    if not isinstance(values, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping")
    return values


def overlay_config(
    base_values: dict[str, object], override_values: dict[str, object]
) -> dict[str, object]:
    """Overlay specified keys while preserving sibling defaults."""
    merged_values = base_values.copy()
    for name, override_value in override_values.items():
        base_value = merged_values.get(name)
        if isinstance(base_value, dict) and isinstance(override_value, dict):
            merged_values[name] = overlay_config(base_value, override_value)
        else:
            merged_values[name] = override_value
    return merged_values


def load_config(config_directory: Path, experiment: str | None = None) -> ExperimentConfig:
    """Load the base settings and optionally overlay a named experiment."""
    config_values = read_yaml_mapping(config_directory / "base.yaml")
    if experiment is not None:
        if not experiment or Path(experiment).name != experiment:
            raise ValueError("experiment must be the filename stem of an experiment YAML")
        experiment_path = config_directory / "experiment" / f"{experiment}.yaml"
        config_values = overlay_config(config_values, read_yaml_mapping(experiment_path))
    return ExperimentConfig.model_validate(config_values)
