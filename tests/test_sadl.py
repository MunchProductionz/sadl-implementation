"""Check SADL's formulas, gradient routing, and experiment overrides on tiny inputs."""

from math import log, log1p, sqrt
from pathlib import Path
from unittest import TestCase

import torch

from sadl.config import load_config
from sadl.loss import (
    compute_sadl_loss,
    excitation_capacity,
    feature_statistics,
    supply_shortfall,
    transmission_capacity,
)
from sadl.loss.variance_covariance import encoder_variance_covariance_penalty


class SadlTests(TestCase):
    def setUp(self) -> None:
        """Load the same settings used by the demo."""
        config_directory = Path(__file__).resolve().parents[1] / "configs"
        self.config = load_config(config_directory, "smoke")

    def test_smoke_config_inherits_nested_defaults(self) -> None:
        """Override the sample and epoch counts while retaining sibling values."""
        self.assertEqual(self.config.data.num_samples, 32)
        self.assertEqual(self.config.training.max_epochs, 1)
        self.assertEqual(self.config.data.batch_size, 16)
        self.assertEqual(self.config.training.learning_rate, 0.001)

    def test_excitation_tracks_sample_variation_over_uncentered_energy(self) -> None:
        """A two-row batch can fill its available mode even with two features."""
        centered = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
        for features, expected in (
            (centered, 1.0),
            (centered + 100, log1p(18 / 10001) / log1p(18)),
            (torch.ones_like(centered), 0.0),
        ):
            with self.subTest(features=features):
                score = excitation_capacity(features, feature_statistics(features), self.config.sadl)
                self.assertAlmostEqual(score.item(), expected, places=6)

    def test_encoder_variance_covariance_penalizes_weak_or_correlated_features(self) -> None:
        """Check healthy features, a variance-floor gradient, and decorrelation."""
        independent = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
        epsilon = self.config.sadl.epsilon
        self.assertEqual(encoder_variance_covariance_penalty(independent, epsilon).item(), 0.0)

        weak = (independent * 0.25).requires_grad_()
        penalty = encoder_variance_covariance_penalty(weak, epsilon)
        (gradient,) = torch.autograd.grad(penalty, weak)
        self.assertGreater(penalty.item(), 0.0)
        self.assertLess((gradient * weak).sum().item(), 0.0)

        duplicated = independent[:, :1].expand(-1, 2)
        self.assertAlmostEqual(
            encoder_variance_covariance_penalty(duplicated, epsilon).item(), (4 / 3) ** 2,
            places=6,
        )

    def test_transmission_matches_analytic_alignment(self) -> None:
        """Check a one-mode channel and an orthogonal endpoint with a different width."""
        encoder = torch.tensor([[-1.0], [-1.0], [1.0], [1.0]], requires_grad=True)
        orthogonal = torch.tensor([[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]])
        settings = self.config.sadl
        aligned = transmission_capacity(
            feature_statistics(encoder), feature_statistics(encoder.detach()), settings
        )
        expected_power = 1 / (1 + settings.ridge_coefficient) ** 2
        expected = log1p(settings.capacity_scale * expected_power) / log1p(settings.capacity_scale)
        self.assertAlmostEqual(aligned.item(), expected, places=6)

        unaligned = transmission_capacity(
            feature_statistics(encoder), feature_statistics(orthogonal), settings
        )
        (gradient,) = torch.autograd.grad(unaligned, encoder)
        self.assertEqual(unaligned.item(), 0.0)
        torch.testing.assert_close(gradient, torch.zeros_like(gradient))

    def test_supply_penalty_gradient_targets_only_the_active_encoder_path(self) -> None:
        """Exercise both strict bottlenecks with a live, trainable projector."""
        variation = torch.tensor([[-1.0], [-1.0], [1.0], [1.0]])
        orthogonal = torch.tensor([[-1.0], [1.0], [-1.0], [1.0]])
        task_loss = torch.tensor(2.0)
        for bottleneck in ("excitation", "transmission"):
            with self.subTest(bottleneck=bottleneck):
                encoder = variation.clone()
                if bottleneck == "excitation":
                    encoder += 10
                encoder.requires_grad_()

                projection_weight = torch.tensor(1.0, requires_grad=True)
                projected = (encoder - encoder.mean()) * projection_weight
                if bottleneck == "transmission":
                    projected = projected + 3 * orthogonal
                target = 1.05 * projected.detach()
                demand_loss = (projected - target).square().mean()
                zero_reference = target.square().mean()

                settings = self.config.sadl
                result = compute_sadl_loss(
                    encoder, projected, task_loss, demand_loss, zero_reference, settings
                )
                expected_demand = sqrt(1 - demand_loss.item() / zero_reference.item())
                expected_log_gap = log(
                    (expected_demand + settings.epsilon)
                    / (result.supply.item() + settings.epsilon)
                )
                self.assertGreater(expected_log_gap, 0.0)
                self.assertAlmostEqual(result.demand.item(), expected_demand, places=6)
                self.assertAlmostEqual(result.supply_penalty.item(), expected_log_gap**2, places=4)
                torch.testing.assert_close(
                    result.total_loss,
                    task_loss + settings.demand_weight * demand_loss
                    + settings.supply_weight * expected_log_gap**2,
                )
                if bottleneck == "excitation":
                    self.assertLess(result.encoder_excitation, result.transmission)
                else:
                    self.assertLess(result.transmission, result.encoder_excitation)

                encoder_gradient, projector_gradient, demand_gradient = torch.autograd.grad(
                    result.supply_penalty,
                    (encoder, projection_weight, demand_loss),
                    allow_unused=True,
                )
                self.assertTrue(encoder_gradient.isfinite().all())
                self.assertGreater(encoder_gradient.norm().item(), 0.0)
                self.assertIsNone(projector_gradient)
                self.assertIsNone(demand_gradient)
                if bottleneck == "transmission":
                    self.assertAlmostEqual((encoder * encoder_gradient).sum().item(), 0.0, places=5)

                (projector_gradient,) = torch.autograd.grad(demand_loss, projection_weight)
                self.assertNotEqual(projector_gradient.item(), 0.0)

                baseline = compute_sadl_loss(
                    encoder,
                    projected,
                    task_loss,
                    demand_loss,
                    zero_reference,
                    settings.model_copy(update={"supply_weight": 0.0}),
                )
                torch.testing.assert_close(
                    baseline.total_loss, task_loss + settings.demand_weight * demand_loss
                )

    def test_supply_penalty_is_inactive_once_demand_is_met(self) -> None:
        """Zero demand, exact agreement, and surplus give zero loss and gradient."""
        for demand_value, supply_value in ((0.0, 0.0), (0.5, 0.5), (0.5, 0.75)):
            with self.subTest(demand=demand_value, supply=supply_value):
                supply = torch.tensor(supply_value, requires_grad=True)
                penalty = supply_shortfall(torch.tensor(demand_value), supply, self.config.sadl.epsilon)
                (gradient,) = torch.autograd.grad(penalty, supply)
                self.assertEqual(penalty.item(), 0.0)
                self.assertEqual(gradient.item(), 0.0)
