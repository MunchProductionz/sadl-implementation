# Initial SADL implementation spec

Build a CPU demo that runs the full SADL objective on small synthetic batches and lets us verify the loss and its gradients directly. Use the formulas in [How Supply and Demand Loss works](../context/sadl.md). Use the paper's finite-batch denominators and the released code's unsmoothed geometric mean. This keeps scores normalized when features outnumber independent sample directions and gives an exactly inactive penalty at zero demand.

## PyTorch loss

Put the loss in `src/sadl/loss/objective.py`. Keep it independent of Lightning. Use small named functions for shared statistics, excitation, transmission, and the scalar supply penalty. Use `torch.minimum` for the bottleneck, `torch.linalg.cholesky` and `torch.linalg.solve_triangular` for whitening, and `torch.linalg.slogdet` for the two log determinants. Use float32 with autocast disabled for capacity calculations and construct identity matrices on the input device. Treat a nonpositive determinant sign as an error.

Use a typed function such as `compute_sadl_loss` that accepts these inputs.

- Aligned, same-device floating-point encoder and projected matrices, with at least two rows and one feature each.
- The scalar task loss, the live scalar demand regularizer loss, and the scalar zero reference from the same regularizer. Require a finite, nonnegative demand loss and a finite, positive zero reference.
- Validated `SadlConfig` carrying demand weight, supply weight, capacity scale, ridge coefficient, and epsilon.

Return a dataclass with `total_loss`, `demand_regularizer_loss`, `supply_penalty`, `demand`, `supply`, `encoder_excitation`, and `transmission`. Keep the loss terms available to autograd. Return detached capacity diagnostics and detach values passed to the logger. Compute demand under no-grad. For transmission, detach only the projected side and keep the encoder-side normalization differentiable. Reject malformed shapes, unsupported dtypes, and device mismatches with clear errors.

## Synthetic Lightning experiment

Use `src/sadl/training/synthetic_regression.py` for the toy model, deterministic data generation, and training step. Generate seeded Gaussian inputs and continuous targets from a fixed linear rule using the first two input features, `target = first input feature − second input feature`. Use this forward path.

```text
inputs → linear encoder → linear projection + BatchNorm1d → linear regression head
```

Initialize the encoder with small, nonzero weights and a shared positive bias, so the demo begins with weak sample differences. Keep the encoder and projected features from the same forward pass. Use mean squared prediction error for the task loss.

Use a deterministic endpoint covariance regularizer as the toy demand objective.

```text
demand regularizer loss = mean of squared entries in (projected covariance − identity)
zero reference = same loss on a shape-matched all-zero projected batch
```

Use the population covariance from the context notes. The reference is `1 / projector width` for this regularizer. Evaluate it under no-grad and pass the live projected loss to the total objective. This simple demand regularizer replaces SIGReg for the toy experiment. Use one in-memory data loader, Adam with the configured learning rate, and a CPU Lightning trainer. Shuffle deterministically and drop incomplete batches to keep BatchNorm and covariance inputs consistent. Log task loss, demand regularizer loss, supply penalty, total loss, demand, supply, and both supply components.

## Config and entry point

Use Pydantic models in `src/sadl/config/settings.py`. Read `configs/base.yaml` with `yaml.safe_load`, recursively overlay one optional experiment file, and validate the result. Reject unknown fields and invalid values. Require at least two input features, positive representation widths and epoch count, and `num_samples >= batch_size >= 2`. Require positive learning rate, capacity scale, and epsilon, a ridge coefficient between zero and one, and nonnegative loss weights. Define the defaults in YAML.

| Config section | Initial additions |
| --- | --- |
| `model` | `input_width: 8`, `encoder_width: 8`, `projector_width: 4`, `encoder_initial_weight_scale: 0.01`, `encoder_initial_bias: 1.0` |
| `sadl` | `demand_weight: 0.1`, `supply_weight: 0.01`, `capacity_scale: 9.0`, `ridge_coefficient: 0.001`, `epsilon: 0.000001` |

Use `scripts/train.py` as the entry point. Support `uv run python scripts/train.py` for defaults and `uv run python scripts/train.py --experiment smoke` for the existing short override. Seed Lightning and the synthetic generation from the merged config. Use a supply weight of zero for a demand-only comparison with the same task, data, and initialization.

## Acceptance checks

- **Excitation.** Two rows `[1, 1]` and `[-1, -1]` give excitation near one with the finite-batch denominator. Adding a large shared offset lowers excitation. Constant features give zero.
- **Transmission.** For identical, centered, nonconstant one-column encoder and projected features above the ridge floor, the sole squared canonical correlation is `1 / (1 + ridge coefficient)²`. Check the transmission value against the resulting normalized log formula. Use another centered fixture with orthogonal sample columns to check zero transmission and finite gradients. Exercise unequal feature widths as well.
- **Gate and gradients.** Confirm zero supply penalty and zero supply gradient when supply meets or exceeds demand, and zero penalty at zero demand. Use deterministic nondegenerate fixtures for each active bottleneck. With a positive penalty, verify an encoder gradient and no projector or demand-loss gradient when backpropagating that term alone. Confirm the live demand term can still update the projector. Away from the floors, the dot product of encoder features with their transmission gradient should be near zero.
- **Config and smoke run.** The smoke override resolves to 32 samples, one epoch, batch size 16, and learning rate 0.001. The CPU run completes with finite losses and diagnostics. Setting the supply weight to zero makes the total equal to task loss plus the weighted demand regularizer irrespective of the measured gap.
