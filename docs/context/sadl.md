# How Supply and Demand Loss works

SADL pairs an existing **demand regularizer** on the projector output with a **supply penalty** on the encoder output. A projector with batch normalization can subtract a component shared by all samples and amplify the small differences that remain. Its output can therefore look well spread even when the encoder barely distinguishes inputs. The supply penalty gives the encoder a direct gradient when its own variation, or the variation it passes to the projector, falls short of what the projector output demands. [Paper, Section 3](https://arxiv.org/html/2611.21596v1#S3)

## Inputs and shared statistics

Use two matrices with one sample per row. Row order must match between encoder features and projected features. Feature widths can differ. If working with sequences, put both tensors in batch-first order before flattening the batch and time axes. The toy project starts with matrices and at least two samples.

```text
centered features = features − mean across sample rows
covariance = transpose(centered features) × centered features / sample count
uncentered energy = max(mean of all squared feature entries, epsilon)
```

In matrix formulas, `×` means matrix multiplication when both operands are matrices. Covariance uses the sample count as the divisor. The uncentered energy includes the shared mean, which is essential to detecting mean-dominated features. An optional diagnostic is `mean covariance diagonal / uncentered energy`, the fraction of energy in sample differences.

## Measure what the encoder supplies

### Excitation measures how much variation the encoder has

Use this same calculation for encoder excitation and projected excitation. The logarithm gives diminishing returns to concentrating variance in one direction. Dividing covariance by uncentered energy makes the score sensitive to a large shared mean.

```text
available modes = min(feature width, sample count − 1)
relative covariance = covariance / uncentered energy
excitation numerator = log determinant(identity + capacity scale × relative covariance)
excitation denominator = available modes × log(1 + capacity scale × feature width / available modes)
excitation = clip(excitation numerator / excitation denominator, 0, 1)
```

### Transmission measures how much variation reaches the projector output

Measure linear alignment across matching samples after accounting for each representation's own covariance. A small relative ridge keeps the covariance matrices invertible, including for rank-deficient batches. Compute the following with live encoder features and detached projected features.

```text
cross-covariance = transpose(centered encoder features) × centered projected features / sample count

ridge scale = max(mean covariance diagonal, epsilon)
regularized covariance = covariance + ridge coefficient × ridge scale × identity
lower factor = Cholesky factor of regularized covariance

left-whitened cross-covariance = triangular solve(encoder lower factor, cross-covariance)
whitened cross-covariance = transpose(triangular solve(projector lower factor, transpose(left-whitened cross-covariance)))

available interface modes = min(encoder width, projector width, sample count − 1)
transmission numerator = log determinant(identity + capacity scale × smaller Gram matrix)
transmission denominator = available interface modes × log(1 + capacity scale)
transmission = clip(transmission numerator / transmission denominator, 0, 1)
supply = min(encoder excitation, transmission)
```

Build the smaller Gram matrix as `whitened cross-covariance × transpose(whitened cross-covariance)` when encoder width is at most projector width. Otherwise, multiply in reverse order. Both products produce the same log determinant after adding the appropriately sized identity. The triangular solves use lower-triangular factors. Transmission scores linear alignment and can be low even when both feature matrices have high excitation. [Paper, Appendix B](https://arxiv.org/html/2611.21596v1#A2)

## Measure demand and apply the penalty

The demand regularizer is a scalar loss on projected features. Smaller values mean better satisfaction. Evaluate the same regularizer on an all-zero tensor with matching shape to obtain a finite, strictly positive zero reference. The objective uses the live loss. The score uses a detached copy of that same value, before weighting.

```text
regularizer satisfaction = clip(1 − detached demand regularizer loss / zero reference, 0, 1)
projected excitation = excitation(detached projected features)
demand = sqrt(regularizer satisfaction × projected excitation)

positive log gap = max(log(demand + epsilon) − log(supply + epsilon), 0)
supply penalty = positive log gap squared

total loss = task loss
           + demand weight × demand regularizer loss
           + supply weight × supply penalty
```

The geometric mean requires both endpoint scores to be high for demand to be high. The log gap measures a relative shortfall. Once supply meets demand, the penalty and its gradient are zero. With a strict supply bottleneck, only the smaller supply component receives the penalty's gradient.

```mermaid
flowchart LR
    Encoder[Live encoder features] --> Excitation[Encoder excitation]
    Encoder --> Transmission
    Projected[Projected features] --> Detached[Detached projected features]
    Detached --> Transmission
    Detached --> Demand[Detached demand]
    Readout[Detached regularizer satisfaction] --> Demand
    Excitation --> Supply[Minimum supply]
    Transmission --> Supply
    Supply --> Penalty[One-sided log gap squared]
    Demand --> Penalty
```

Keep the encoder's uncentered energy and ridge scale in the computation graph. Detaching either can change gradients even if the forward score is identical. The task and demand regularizer keep their usual gradients. The supply penalty reaches the encoder through its live features and has no direct path to the projector. At exactly constant encoder features, both supply gradients vanish even if the scalar penalty is positive. At exactly zero cross-covariance, the transmission value and its first-order gradient are zero. [Paper, Section 3.4 and appendices A.6 and B](https://arxiv.org/html/2611.21596v1#S3.SS4)

## Paper and released code details

- **Normalization.** The excitation and transmission formulas above use the paper's finite-batch mode counts. The released code divides excitation by `feature width × log(1 + capacity scale)` and transmission by `min(encoder width, projector width) × log(1 + capacity scale)`. They agree when the centered batch can support the corresponding width. [Paper, Equations 3 and 5](https://arxiv.org/html/2611.21596v1#S3.SS2) · [Released capacity functions](https://github.com/zju3dv/SADL/blob/dc19e23622091251d84ce31cf69b6f8c9e5c493c/src/model/collapse_study/regularizers.py#L185)
- **Smoothing.** Appendix B adds epsilon inside the geometric mean as well as inside each log in the penalty. The released training branch uses the unsmoothed geometric mean shown above and adds epsilon only in the log comparison. With released smoothing, zero demand gives zero penalty for any nonnegative supply. With Appendix B smoothing, even two zero demand inputs yield demand equal to epsilon. [Paper, Algorithm 1](https://arxiv.org/html/2611.21596v1#A2) · [Released demand and penalty](https://github.com/zju3dv/SADL/blob/dc19e23622091251d84ce31cf69b6f8c9e5c493c/src/model/collapse_study/regularizers.py#L765)
- **Precision and calibration.** Compute capacities in float32 with autocast off. Use Cholesky solves for whitening and a log determinant directly, without forming inverses or differentiating an eigendecomposition. The released implementation caches the zero reference and preserves the training RNG state while calibrating its stochastic regularizer. The toy regularizer can evaluate its zero reference directly under no-grad. The control recipe uses equal interpolation weights, capacity scale 9, ridge coefficient 0.001, epsilon 0.000001, and supply weight 0.01. [Paper, Appendix B](https://arxiv.org/html/2611.21596v1#A2) · [Released calibration](https://github.com/zju3dv/SADL/blob/dc19e23622091251d84ce31cf69b6f8c9e5c493c/src/model/collapse_study/regularizers.py#L564)
