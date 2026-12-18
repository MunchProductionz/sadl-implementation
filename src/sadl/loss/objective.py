"""Compute SADL capacities and the supply penalty in plain PyTorch."""

from dataclasses import dataclass
from math import log1p

import torch
from torch import Tensor

from sadl.config import SadlConfig


@dataclass(frozen=True)
class FeatureStatistics:
    centered_features: Tensor
    covariance: Tensor


@dataclass(frozen=True)
class SadlLoss:
    total_loss: Tensor
    demand_regularizer_loss: Tensor
    supply_penalty: Tensor
    demand: Tensor
    supply: Tensor
    encoder_excitation: Tensor
    transmission: Tensor


def feature_statistics(features: Tensor) -> FeatureStatistics:
    """Center columns over samples and compute the population covariance."""
    centered_features = features - features.mean(dim=0, keepdim=True)
    covariance = centered_features.T @ centered_features / features.size(0)
    return FeatureStatistics(centered_features, covariance)


def identity_like(square_matrix: Tensor) -> Tensor:
    """Create an identity matrix on the same device and with the same dtype."""
    return torch.eye(
        square_matrix.size(0), device=square_matrix.device, dtype=square_matrix.dtype
    )


def positive_log_determinant(matrix: Tensor) -> Tensor:
    """Return the log determinant of a matrix with positive determinant."""
    determinant_sign, log_determinant = torch.linalg.slogdet(matrix)
    if not determinant_sign > 0:
        raise ValueError("SADL capacity matrix must have a positive determinant")
    return log_determinant


def excitation_capacity(
    features: Tensor, statistics: FeatureStatistics, config: SadlConfig
) -> Tensor:
    """Score sample variation relative to total uncentered feature energy."""
    sample_count, feature_width = features.shape
    available_modes = min(feature_width, sample_count - 1)
    uncentered_energy = features.square().mean().clamp_min(config.epsilon)
    relative_covariance = statistics.covariance / uncentered_energy
    capacity_matrix = identity_like(relative_covariance) + config.capacity_scale * relative_covariance
    maximum = available_modes * log1p(config.capacity_scale * feature_width / available_modes)
    return (positive_log_determinant(capacity_matrix) / maximum).clamp(0.0, 1.0)


def whitening_factor(covariance: Tensor, config: SadlConfig) -> Tensor:
    """Factor the covariance with a differentiable variance-relative ridge."""
    ridge_scale = covariance.diagonal().mean().clamp_min(config.epsilon)
    ridge = config.ridge_coefficient * ridge_scale * identity_like(covariance)
    regularized_covariance = covariance + ridge
    return torch.linalg.cholesky(regularized_covariance)


def transmission_capacity(
    encoder: FeatureStatistics, projected: FeatureStatistics, config: SadlConfig
) -> Tensor:
    """Score linear alignment across matching, whitened sample rows."""
    sample_count = encoder.centered_features.size(0)
    cross_covariance = encoder.centered_features.T @ projected.centered_features / sample_count
    encoder_factor = whitening_factor(encoder.covariance, config)
    projected_factor = whitening_factor(projected.covariance, config)
    left_whitened = torch.linalg.solve_triangular(encoder_factor, cross_covariance, upper=False)
    whitened = torch.linalg.solve_triangular(projected_factor, left_whitened.T, upper=False).T

    encoder_width, projector_width = whitened.shape
    if encoder_width <= projector_width:
        gram_matrix = whitened @ whitened.T
    else:
        gram_matrix = whitened.T @ whitened
    available_modes = min(encoder_width, projector_width, sample_count - 1)
    capacity_matrix = identity_like(gram_matrix) + config.capacity_scale * gram_matrix
    maximum = available_modes * log1p(config.capacity_scale)
    return (positive_log_determinant(capacity_matrix) / maximum).clamp(0.0, 1.0)


def supply_shortfall(demand: Tensor, supply: Tensor, epsilon: float) -> Tensor:
    """Penalize the squared positive log gap between demand and supply."""
    log_gap = (demand + epsilon).log() - (supply + epsilon).log()
    return log_gap.relu().square()


def validate_loss_inputs(
    encoder_features: Tensor,
    projected_features: Tensor,
    task_loss: Tensor,
    demand_regularizer_loss: Tensor,
    zero_reference: Tensor,
) -> None:
    """Check the tensor shapes, dtypes, devices, and demand calibration."""
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    for features in (encoder_features, projected_features):
        if features.ndim != 2 or features.size(0) < 2 or features.size(1) < 1:
            raise ValueError("Feature matrices must have at least two rows and one column")
        if features.dtype not in supported_dtypes:
            raise ValueError("Feature matrices must have a floating-point dtype supported by SADL")
    if encoder_features.size(0) != projected_features.size(0):
        raise ValueError("Feature matrices must have matching sample counts")
    if projected_features.device != encoder_features.device:
        raise ValueError("Feature matrices must be on the same device")
    for scalar in (task_loss, demand_regularizer_loss, zero_reference):
        if scalar.ndim != 0 or scalar.dtype not in supported_dtypes:
            raise ValueError("Losses and the zero reference must be floating-point scalars")
        if scalar.device != encoder_features.device:
            raise ValueError("Losses, zero reference, and features must be on the same device")
    demand_value = demand_regularizer_loss.detach().item()
    reference_value = zero_reference.detach().item()
    if not 0 <= demand_value < float("inf"):
        raise ValueError("The demand regularizer loss must be finite and nonnegative")
    if not 0 < reference_value < float("inf"):
        raise ValueError("The zero reference must be finite and positive")


def compute_sadl_loss(
    encoder_features: Tensor,
    projected_features: Tensor,
    task_loss: Tensor,
    demand_regularizer_loss: Tensor,
    zero_reference: Tensor,
    config: SadlConfig,
) -> SadlLoss:
    """Combine task and demand losses with a supply penalty routed to the encoder."""
    validate_loss_inputs(
        encoder_features, projected_features, task_loss, demand_regularizer_loss, zero_reference
    )
    with torch.autocast(device_type=encoder_features.device.type, enabled=False):
        encoder_features = encoder_features.float()
        encoder = feature_statistics(encoder_features)

        with torch.no_grad():
            projected_features = projected_features.detach().float()
            projected = feature_statistics(projected_features)
            satisfaction = (1.0 - demand_regularizer_loss / zero_reference).clamp(0.0, 1.0)
            projected_excitation = excitation_capacity(projected_features, projected, config)
            demand = (satisfaction.float() * projected_excitation).sqrt()

        encoder_excitation = excitation_capacity(encoder_features, encoder, config)
        transmission = transmission_capacity(encoder, projected, config)
        supply = torch.minimum(encoder_excitation, transmission)
        supply_penalty = supply_shortfall(demand, supply, config.epsilon)

    total_loss = (
        task_loss
        + config.demand_weight * demand_regularizer_loss
        + config.supply_weight * supply_penalty
    )
    return SadlLoss(
        total_loss=total_loss,
        demand_regularizer_loss=demand_regularizer_loss,
        supply_penalty=supply_penalty,
        demand=demand,
        supply=supply.detach(),
        encoder_excitation=encoder_excitation.detach(),
        transmission=transmission.detach(),
    )
