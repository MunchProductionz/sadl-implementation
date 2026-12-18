"""Define the result format shared by the comparison runner and HTML renderer."""

from pydantic import BaseModel, FiniteFloat, model_validator


class StepMetrics(BaseModel):
    task_loss: FiniteFloat
    demand_regularizer_loss: FiniteFloat
    supply_penalty: FiniteFloat
    total_loss: FiniteFloat
    demand: FiniteFloat
    supply: FiniteFloat
    encoder_excitation: FiniteFloat
    transmission: FiniteFloat


class ComparisonRun(BaseModel):
    name: str
    label: str
    supply_weight: FiniteFloat
    steps: list[StepMetrics]


class ComparisonResults(BaseModel):
    seed: int
    epochs: int
    samples: int
    batch_size: int
    runs: list[ComparisonRun]

    @model_validator(mode="after")
    def validate_comparison(self) -> "ComparisonResults":
        """Require matching step counts and one SADL run for the gate chart."""
        if self.epochs < 1 or self.samples < self.batch_size or self.batch_size < 2:
            raise ValueError("Results must describe complete batches over at least one epoch")
        expected_steps = self.epochs * (self.samples // self.batch_size)
        run_names = set()
        for run in self.runs:
            if run.name in run_names or len(run.steps) != expected_steps:
                raise ValueError("Runs must have unique names and matching complete step histories")
            run_names.add(run.name)
        if "sadl" not in run_names:
            raise ValueError("Results must include a run named 'sadl'")
        return self
