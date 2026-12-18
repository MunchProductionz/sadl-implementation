"""Train a small regression model with SADL on seeded synthetic data."""

from collections.abc import Callable, Sequence

import lightning
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from sadl.config import ExperimentConfig
from sadl.loss import compute_sadl_loss, feature_statistics, identity_like
from sadl.loss.variance_covariance import encoder_variance_covariance_penalty


def build_training_loader(config: ExperimentConfig) -> DataLoader:
    """Generate seeded regression samples and shuffle complete batches."""
    generator = torch.Generator().manual_seed(config.seed)
    inputs = torch.randn(config.data.num_samples, config.model.input_width, generator=generator)
    targets = inputs[:, :1] - inputs[:, 1:2]
    return DataLoader(
        TensorDataset(inputs, targets),
        batch_size=config.data.batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
    )


def covariance_regularizer(projected_features: Tensor) -> Tensor:
    """Measure the mean squared difference from identity covariance."""
    covariance = feature_statistics(projected_features).covariance
    return (covariance - identity_like(covariance)).square().mean()


class SyntheticRegression(lightning.LightningModule):
    def __init__(
        self,
        config: ExperimentConfig,
        record_step: Callable[[dict[str, Tensor]], None] | None = None,
    ) -> None:
        """Create the encoder, projector, and regression head."""
        super().__init__()
        self.config = config
        self.record_step = record_step
        self.encoder = nn.Linear(config.model.input_width, config.model.encoder_width)
        self.projector = nn.Sequential(
            nn.Linear(config.model.encoder_width, config.model.projector_width),
            nn.BatchNorm1d(config.model.projector_width),
        )
        self.regression_head = nn.Linear(config.model.projector_width, 1)
        with torch.no_grad():
            self.encoder.weight.mul_(config.model.encoder_initial_weight_scale)
            self.encoder.bias.fill_(config.model.encoder_initial_bias)

    def training_step(self, batch: Sequence[Tensor], batch_idx: int) -> Tensor:
        """Compute and log the complete SADL objective for one batch."""
        inputs, targets = batch
        encoder_features = self.encoder(inputs)
        projected_features = self.projector(encoder_features)
        predictions = self.regression_head(projected_features)
        task_loss = nn.functional.mse_loss(predictions, targets)
        demand_regularizer_loss = covariance_regularizer(projected_features)
        with torch.no_grad():
            zero_reference = covariance_regularizer(torch.zeros_like(projected_features))

        result = compute_sadl_loss(
            encoder_features,
            projected_features,
            task_loss,
            demand_regularizer_loss,
            zero_reference,
            self.config.sadl,
        )
        total_loss = result.total_loss
        encoder_weight = self.config.training.encoder_variance_covariance_weight
        if encoder_weight > 0:
            encoder_penalty = encoder_variance_covariance_penalty(
                encoder_features, self.config.sadl.epsilon
            )
            total_loss = total_loss + encoder_weight * encoder_penalty

        metrics = {
            "task_loss": task_loss.detach(),
            "demand_regularizer_loss": result.demand_regularizer_loss.detach(),
            "supply_penalty": result.supply_penalty.detach(),
            "total_loss": total_loss.detach(),
            "demand": result.demand,
            "supply": result.supply,
            "encoder_excitation": result.encoder_excitation,
            "transmission": result.transmission,
        }
        self.log_dict(
            metrics, on_step=False, on_epoch=True, logger=False, batch_size=inputs.size(0)
        )
        if self.record_step is not None:
            self.record_step(metrics)
        return total_loss

    def configure_optimizers(self) -> torch.optim.Adam:
        """Optimize the toy model with Adam."""
        return torch.optim.Adam(self.parameters(), lr=self.config.training.learning_rate)
