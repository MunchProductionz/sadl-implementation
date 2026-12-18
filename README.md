# Supply and Demand Loss (SADL)

A small project for understanding and testing the SADL loss on synthetic data. It focuses on the loss computation and its gradients. Reproducing the paper's benchmarks is outside the scope of this project.

[Research paper](https://arxiv.org/abs/2611.21596) · [Authors' PyTorch implementation](https://github.com/zju3dv/SADL)

## Setup

Install uv and run this from the repository root. The project supports Python 3.12 and 3.13.

```sh
uv sync --locked
```

Run the one-epoch CPU experiment and the focused tests.

```sh
uv run python scripts/train.py --experiment smoke
uv run python -m unittest discover -s tests
```

Omit `--experiment smoke` to use the base config. The script prints the final epoch's losses and capacities.

## Training dashboard

```sh
uv run python scripts/compare.py
uv run python scripts/visualize.py
```

Open [the offline dashboard](outputs/comparison/visualization/dashboard.html). Each experiment stores its per-step JSON in `outputs/<experiment>/results/` and its generated dashboard in `outputs/<experiment>/visualization/`. The visualization script embeds the JSON in the HTML template in `src/sadl/visualization/`.

For a separate experiment directory, pass `--output-dir outputs/<experiment>` to the comparison script and `--results outputs/<experiment>/results/results.json` to the visualization script.

The two comparison charts pair **task MSE** with **encoder excitation** so a change in representation quality is visible alongside regression error. The **SADL demand and supply** chart shades the steps where the penalty is active. Use the legend to hide methods and the step slider to inspect the same batch across charts.

The suite uses the same seed, initialization, and batch order for task-only, endpoint covariance, SADL, and direct encoder variance/covariance regularization. The last method adds the variance and covariance terms of VICReg to a single encoder view with equal coefficients and a combined weight of 1.0. This puts the initial variance-floor penalty on roughly the same scale as the toy task loss. The weights are illustrative, and each line shows one seeded run. [VICReg paper](https://arxiv.org/abs/2105.04906)

## Layout

| Path | Purpose |
| --- | --- |
| `src/sadl/config/` | Typed config models and YAML loading |
| `src/sadl/loss/` | PyTorch loss and capacity calculations |
| `src/sadl/training/` | Synthetic data and Lightning training |
| `src/sadl/visualization/` | Result schema and offline dashboard template |
| `configs/base.yaml` | Defaults for all experiments |
| `configs/experiment/` | Overrides for individual experiments |
| `data/` | Local data artifacts, if needed. The demo generates dummy data in memory. |
| `docs/` | Notes connecting the equations to the implementation |
| `scripts/` | Runnable experiment entry points |
| `outputs/` | Raw comparison results and generated dashboards |

The config loader recursively overlays one experiment YAML on `configs/base.yaml`, then validates the merged values with Pydantic. For example, `smoke.yaml` reduces the sample count and epoch count while inheriting the base batch size and learning rate.

See [How SADL works](docs/context/sadl.md) for the formulas and gradient paths.
