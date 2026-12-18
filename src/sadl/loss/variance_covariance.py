"""Variance and covariance terms for direct encoder regularization."""

from torch import Tensor

from .objective import feature_statistics


def encoder_variance_covariance_penalty(features: Tensor, epsilon: float) -> Tensor:
    """Penalize standard deviations below one and off-diagonal covariance."""
    sample_count, feature_width = features.shape
    covariance = feature_statistics(features).covariance * sample_count / (sample_count - 1)
    variance = covariance.diagonal()
    standard_deviations = (variance + epsilon).sqrt()
    variance_penalty = (1.0 - standard_deviations).relu().mean()
    off_diagonal_covariance = covariance - variance.diag()
    covariance_penalty = off_diagonal_covariance.square().sum() / feature_width
    return variance_penalty + covariance_penalty
